"""Semantic embedding and Foreign Key graph expansion for 50-table Schema Context Pruning."""

from __future__ import annotations

import math
import re
from collections import deque

import numpy as np
from pydantic import BaseModel, Field

from slm_sql_guard.sql_agent.catalog import (
    EnterpriseSchemaCatalog,
    TableMetadata,
    build_50_table_catalog,
)


class PrunedTableScore(BaseModel):
    """Relevance score and selection reason for a pruned table."""

    table_name: str
    domain: str
    score: float
    selection_reason: str


class SchemaPruningResult(BaseModel):
    """Output of pruning the 50-table corporate schema for a natural-language question."""

    question: str
    total_catalog_tables: int
    selected_tables: list[str]
    bridge_tables_added: list[str]
    scored_tables: list[PrunedTableScore]
    pruned_ddl: str
    full_schema_token_estimate: int
    pruned_schema_token_estimate: int
    token_reduction_pct: float


class PruningBenchmarkCase(BaseModel):
    """Ground-truth analytical query and required tables for pruning evaluation."""

    question: str
    expected_tables: list[str]


class PruningEvaluationReport(BaseModel):
    """Benchmark metrics for Schema Context Pruning across multi-hop analytical queries."""

    total_queries: int = Field(ge=1)
    top_k: int = Field(ge=1)
    avg_recall_at_k: float
    avg_token_reduction_pct: float
    perfect_recall_queries: int


def _normalize_text(text: str) -> str:
    replacements = str.maketrans("áéíóúüñ", "aeiouun")
    cleaned = text.lower().translate(replacements)
    return re.sub(r"[^a-z0-9_\s]", " ", cleaned)


def _tokenize_with_ngrams(text: str) -> list[str]:
    norm = _normalize_text(text)
    words = [w for w in norm.split() if len(w) >= 2]
    tokens: list[str] = list(words)
    for word in words:
        if len(word) >= 4:
            tokens.append(word[:4])
            for idx in range(len(word) - 2):
                tokens.append(f"#{word[idx : idx + 3]}")
    return tokens


class SchemaContextPruner:
    """Retrieves the minimal connectable subset of tables from the 50-table schema."""

    def __init__(self, catalog: EnterpriseSchemaCatalog | None = None) -> None:
        self.catalog = catalog or build_50_table_catalog()
        self.tables: list[TableMetadata] = self.catalog.tables
        self._table_index: dict[str, int] = {t.table_name: i for i, t in enumerate(self.tables)}
        self._fk_adj: dict[str, set[str]] = self._build_fk_graph()
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray = np.zeros(1, dtype=np.float32)
        self._table_matrix: np.ndarray = np.zeros((1, 1), dtype=np.float32)
        self._fit_table_embeddings()
        self._full_ddl_tokens = max(1, len(self.catalog.render_prompt_ddl(redact_pii=True)) // 4)

    def _build_fk_graph(self) -> dict[str, set[str]]:
        adj: dict[str, set[str]] = {t.table_name: set() for t in self.tables}
        for table in self.tables:
            for target in table.foreign_key_targets:
                if target in adj:
                    adj[table.table_name].add(target)
                    adj[target].add(table.table_name)
        return adj

    def _table_document(self, table: TableMetadata) -> str:
        col_terms = " ".join(f"{c.name} {c.description}" for c in table.columns if not c.is_pii)
        synonyms = " ".join(table.business_synonyms)
        return (
            f"{table.table_name} {table.table_name.replace('_', ' ')} "
            f"{table.domain} {table.description} {synonyms} {col_terms}"
        )

    def _fit_table_embeddings(self) -> None:
        docs = [self._table_document(t) for t in self.tables]
        tokenized_docs = [_tokenize_with_ngrams(doc) for doc in docs]

        df: dict[str, int] = {}
        for tok_list in tokenized_docs:
            for tok in set(tok_list):
                df[tok] = df.get(tok, 0) + 1

        sorted_vocab = sorted(df.keys())
        self._vocab = {tok: idx for idx, tok in enumerate(sorted_vocab)}
        n_docs = len(docs)
        self._idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df[tok])) + 1.0 for tok in sorted_vocab],
            dtype=np.float32,
        )

        mat = np.zeros((n_docs, len(sorted_vocab)), dtype=np.float32)
        for row_idx, tok_list in enumerate(tokenized_docs):
            for tok in tok_list:
                col_idx = self._vocab[tok]
                mat[row_idx, col_idx] += 1.0
            mat[row_idx] *= self._idf
            norm = float(np.linalg.norm(mat[row_idx]))
            if norm > 1e-6:
                mat[row_idx] /= norm
        self._table_matrix = mat

    def _embed_query(self, question: str) -> np.ndarray:
        vec = np.zeros(len(self._vocab), dtype=np.float32)
        for tok in _tokenize_with_ngrams(question):
            if tok in self._vocab:
                vec[self._vocab[tok]] += 1.0
        vec *= self._idf
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            vec /= norm
        return vec

    def _shortest_fk_path(self, start: str, goal: str, max_hops: int = 2) -> list[str]:
        if start == goal:
            return [start]
        queue: deque[list[str]] = deque([[start]])
        visited = {start}
        while queue:
            path = queue.popleft()
            if len(path) - 1 >= max_hops:
                continue
            current = path[-1]
            for neighbor in sorted(self._fk_adj.get(current, set())):
                if neighbor == goal:
                    return [*path, neighbor]
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append([*path, neighbor])
        return []

    def prune(self, question: str, top_k: int = 6) -> SchemaPruningResult:
        """Select the top_k relevant tables plus minimal FK join bridge tables."""
        effective_k = max(1, min(top_k, len(self.tables)))
        q_vec = self._embed_query(question)
        sims = self._table_matrix @ q_vec
        norm_q = _normalize_text(question)

        scores: list[tuple[float, str]] = []
        for idx, table in enumerate(self.tables):
            bonus = 0.0
            t_clean = table.table_name.replace("_", " ")
            if re.search(rf"\b{re.escape(table.table_name)}\b", norm_q) or re.search(
                rf"\b{re.escape(t_clean)}\b", norm_q
            ):
                bonus += 0.65
            for syn in table.business_synonyms:
                norm_syn = _normalize_text(syn).strip()
                if norm_syn and re.search(rf"\b{re.escape(norm_syn)}\b", norm_q):
                    bonus += 0.35
            scores.append((float(sims[idx]) + bonus, table.table_name))

        scores.sort(key=lambda item: (-item[0], item[1]))
        seed_tables = [name for _, name in scores[:effective_k]]
        score_lookup = {name: round(sc, 4) for sc, name in scores}

        selected: list[str] = list(seed_tables)
        bridge_added: list[str] = []

        # Connect top-3 highest-confidence seed tables through 2-hop FK bridges
        anchor_seeds = seed_tables[: min(3, len(seed_tables))]
        for i, src in enumerate(anchor_seeds):
            for dst in anchor_seeds[i + 1 :]:
                path = self._shortest_fk_path(src, dst, max_hops=2)
                for node in path[1:-1]:
                    if node not in selected and len(selected) < effective_k + 2:
                        selected.append(node)
                        bridge_added.append(node)

        scored_items = [
            PrunedTableScore(
                table_name=name,
                domain=self.catalog.get_table(name).domain,
                score=score_lookup.get(name, 0.0),
                selection_reason="fk_bridge" if name in bridge_added else "semantic_top_k",
            )
            for name in selected
        ]

        pruned_ddl = self.catalog.render_prompt_ddl(selected, redact_pii=True)
        pruned_tokens = max(1, len(pruned_ddl) // 4)
        reduction_pct = round(
            (1.0 - (pruned_tokens / float(self._full_ddl_tokens))) * 100.0,
            2,
        )

        return SchemaPruningResult(
            question=question,
            total_catalog_tables=len(self.tables),
            selected_tables=selected,
            bridge_tables_added=bridge_added,
            scored_tables=scored_items,
            pruned_ddl=pruned_ddl,
            full_schema_token_estimate=self._full_ddl_tokens,
            pruned_schema_token_estimate=pruned_tokens,
            token_reduction_pct=reduction_pct,
        )

    def evaluate_pruning_recall(
        self,
        cases: list[PruningBenchmarkCase] | None = None,
        top_k: int = 6,
    ) -> PruningEvaluationReport:
        """Evaluate table Recall@k and token savings across corporate analytical queries."""
        eval_cases = cases or default_pruning_benchmark_cases()
        recalls: list[float] = []
        reductions: list[float] = []
        perfect = 0

        for case in eval_cases:
            res = self.prune(case.question, top_k=top_k)
            chosen = set(res.selected_tables)
            expected = set(case.expected_tables)
            hit_ratio = len(chosen & expected) / float(max(1, len(expected)))
            recalls.append(hit_ratio)
            reductions.append(res.token_reduction_pct)
            if hit_ratio >= 1.0 - 1e-6:
                perfect += 1

        return PruningEvaluationReport(
            total_queries=len(eval_cases),
            top_k=top_k,
            avg_recall_at_k=round(sum(recalls) / len(recalls), 4),
            avg_token_reduction_pct=round(sum(reductions) / len(reductions), 2),
            perfect_recall_queries=perfect,
        )


def default_pruning_benchmark_cases() -> list[PruningBenchmarkCase]:
    """Return canonical multi-table analytical queries across the 6 corporate domains."""
    return [
        PruningBenchmarkCase(
            question=(
                "¿Cuál es el total facturado en facturas pagadas "
                "por segmento de mercado del cliente?"
            ),
            expected_tables=["invoices", "customers", "market_segments"],
        ),
        PruningBenchmarkCase(
            question="¿Cuántos empleados activos hay por departamento y centro de coste?",
            expected_tables=["employees", "departments", "cost_centers"],
        ),
        PruningBenchmarkCase(
            question="Mostrar el stock de inventario actual por almacén y categoría de producto",
            expected_tables=["inventory_levels", "warehouses", "products", "product_categories"],
        ),
        PruningBenchmarkCase(
            question="Importe total de pedidos de compra por proveedor y centro de coste",
            expected_tables=["purchase_orders", "suppliers", "cost_centers"],
        ),
        PruningBenchmarkCase(
            question="Tickets de soporte abiertos por prioridad y acuerdo SLA del cliente",
            expected_tables=["support_tickets", "sla_agreements", "customers"],
        ),
        PruningBenchmarkCase(
            question="Duración media de incidentes de producción por despliegue y cluster GPU",
            expected_tables=["incidents", "service_deployments", "cloud_clusters"],
        ),
    ]
