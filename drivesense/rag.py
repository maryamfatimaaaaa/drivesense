"""Lightweight retrieval-augmented generation over a curated 20-rule knowledge base.

Retrieval = metadata filter (road type) + Okapi BM25 over title+text+tags.
The query is *constructed from the evidence* (never from free user text), so the
retriever cannot be steered by prompt-injection strings.
"""
from __future__ import annotations

import json
import re

import numpy as np
from rank_bm25 import BM25Okapi

from . import config as C

TOKEN = re.compile(r"[a-z0-9]+")


def tok(s: str):
    return TOKEN.findall(s.lower())


class RuleRetriever:
    def __init__(self, path=C.KB_PATH):
        self.rules = json.loads(open(path, encoding="utf-8").read())
        self.by_id = {r["id"]: r for r in self.rules}
        docs = [tok(r["title"] + " " + r["text"] + " " + " ".join(r["tags"]) * 2) for r in self.rules]
        self.bm25 = BM25Okapi(docs, k1=1.2, b=0.75)

    @staticmethod
    def query_from_evidence(ev: dict) -> str:
        q = []
        f = ev["features"]
        counts = {e["type"]: 0 for e in ev["events"]}
        for e in ev["events"]:
            counts[e["type"]] += 1
        if counts.get("hard_brake"):
            q += ["hard braking", "following distance"] * min(2, counts["hard_brake"])
        if counts.get("sudden_acceleration"):
            q += ["sudden acceleration"]
        if counts.get("swerve"):
            q += ["swerve lane change weaving"]
        if f.get("frac_over_limit", 0) > 0.2:
            q += ["speeding speed limit over limit"]
        if f.get("speed_std", 0) > 6:
            q += ["inconsistent speed speed variation"]
        if f.get("heading_change_deg", 0) > 60:
            q += ["sharp turn turning"]
        tc = ev.get("traffic") or {}
        if (tc.get("tc_motorcycle") or 0) >= 3:
            q += ["motorcycles mixed traffic"]
        if (tc.get("tc_total_vehicles") or 0) >= 6:
            q += ["dense traffic"]
        if (tc.get("tc_truck") or 0) + (tc.get("tc_bus") or 0) >= 1:
            q += ["trucks heavy vehicles"]
        if (tc.get("tc_person") or 0) >= 1:
            q += ["pedestrians"]
        if not q:
            q = ["keep a steady speed following distance"]
        return " ".join(q)

    def retrieve(self, ev: dict, k=C.RAG_TOP_K, query: str | None = None):
        query = query or self.query_from_evidence(ev)
        scores = self.bm25.get_scores(tok(query))
        road = ev.get("road_type", "any")
        for i, r in enumerate(self.rules):
            if "any" not in r["road_types"] and road not in r["road_types"]:
                scores[i] = -np.inf          # metadata filter: wrong-road speed limits never retrieved
        order = np.argsort(scores)[::-1]
        hits = [dict(self.rules[i], score=round(float(scores[i]), 3)) for i in order[:k] if scores[i] > 0]
        return hits, query
