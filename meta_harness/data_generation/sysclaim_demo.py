"""Scripted responses for the supplied fictional paper, never a live verifier.

This transport exercises the real extraction/generation code and all its gates.
Its source readings and judgments are programmed fixtures. They do not measure
vision, entailment, contradiction, or scientific annotation quality.
"""
from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path
from typing import Any

from .factual_inventory_extractor import VLLMChatClient

VALUES = {"accuracy": {"A": "92.0", "B": "88.0"},
          "latency": {"A": "12.0", "B": "18.0"}}
UNITS = {"accuracy": "%", "latency": "ms"}
# Filled with immutable source fingerprints by the release builder.
TOY_SOURCE_SHA256: dict[str, str] = {
    "main.tex": "e33a5ade8f528e55eb71df85f512a1c9998adaf5d4c1b96851dce66602c02512",
    "sections/results.tex": "49a6aa7101a32184b97d45c58f4eee6e82627e0acf4d54310e9a25b818b5f0a5",
    "sections/setup.tex": "dbf9b364ad0a19a62ecf3bd9b5f76609663e22e058e842513bc301863c400836"
}


def assert_toy_project(folder: str | Path) -> None:
    root = Path(folder).resolve()
    if not TOY_SOURCE_SHA256:
        raise RuntimeError("Toy source fingerprints are missing from this release.")
    for name, digest in TOY_SOURCE_SHA256.items():
        p = root / name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError("Scripted mode requires the unmodified bundled toy paper.")


def demo_config():
    """Small run using the two result tables; extraction still renders the figure."""
    from .sysclaim_pipeline import PipelineConfig
    return PipelineConfig(main_file="main.tex", dpi=160, visual_types=("table",),
        sampling={"n_bundles": 1, "pair_fraction": 1.0, "seed": 42,
                  "check_image_paths": True},
        entailed={"evidence_expansion": False, "verbose": False},
        refuted={"verbose": False})


class ScriptedToyTransport:
    def __init__(self, visuals: list[dict[str, Any]]):
        by_label = {v.get("latex_label"): v for v in visuals}
        if not {"tab:accuracy", "tab:latency"} <= set(by_label):
            raise ValueError("The scripted transport requires both original toy tables.")
        self.metric_paths = {metric: Path(by_label["tab:" + metric]["image_path"]).resolve()
                             for metric in VALUES}
        self.metrics: dict[str, str] = {}
        self.calls = 0

    def _bind(self, source_id: str) -> str:
        if source_id in self.metrics:
            return self.metrics[source_id]
        # The sampler hashes absolute path + normalized caption. Reconstruct only
        # that identifier, not an image reading; measurements remain fixed data.
        from .evidence_bundle_sampler import _digest, _normal, _render_text
        for metric, visual in self.visuals_by_metric.items():
            sid = "v:" + _digest(str(self.metric_paths[metric]) + "\0" +
                                  _normal(_render_text(visual["caption"])))
            if sid == source_id:
                self.metrics[source_id] = metric
                return metric
        raise RuntimeError("Scripted fixture received an unknown visual source.")

    def _ids(self, packet: dict) -> set[str]:
        if "image_manifest" in packet:
            return {v["source_id"] for v in packet["image_manifest"]}
        return {v["source_id"] for v in packet.get("sources", [])
                if v.get("modality") == "visual"}

    def _meaning(self, claim: str) -> tuple[str, list[str], str]:
        lower = claim.casefold()
        accuracy_id = next(k for k,v in self.metrics.items() if v == "accuracy")
        latency_id = next(k for k,v in self.metrics.items() if v == "latency")
        if "identities" in lower:
            return "parallel", [accuracy_id, latency_id], "different" if "different" in lower else "matching"
        numbers = re.findall(r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?", claim)
        if not numbers:
            raise RuntimeError("Unsupported scripted claim without a controlled value.")
        number = Decimal(numbers[-1])
        if "difference" in lower or "percentage point" in lower:
            metric = "latency" if "latency" in lower else "accuracy"
            owners = re.search(r"(?:computed as|difference of)\s+(A|B).*?minus\s+(A|B)", claim, re.I)
            a,b = (owners[1].upper(),owners[2].upper()) if owners else ("A","B")
            truth = Decimal(VALUES[metric][a]) - Decimal(VALUES[metric][b])
            sid = accuracy_id if metric == "accuracy" else latency_id
            return "analytical", [sid], "entailed" if number == truth else "refuted"
        if ("the one with" in lower or "the method with" in lower) and "accuracy" in lower:
            owner = "B" if re.search(r"\b(?:lower|smaller)\s+(?:test\s+)?accuracy",lower) else "A"
            return "sequential", [accuracy_id,latency_id], "entailed" if number == Decimal(VALUES["latency"][owner]) else "refuted"
        if "accuracy" in lower and "latency" in lower and (";" in lower or " and " in lower):
            clauses=re.split(r";|\band\b",claim)
            valid=True
            for clause in clauses:
                metric="latency" if "latency" in clause.casefold() else "accuracy"
                owner=re.search(r"\b(A|B)\b",clause)
                values=re.findall(r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?",clause)
                if owner and values:
                    valid &= Decimal(values[-1])==Decimal(VALUES[metric][owner[1]])
            return "parallel", [accuracy_id,latency_id], "entailed" if valid else "refuted"
        metric = "latency" if "latency" in lower else "accuracy"
        owner = re.search(r"\b(A|B)\b",claim)
        if not owner:
            raise RuntimeError("Unsupported scripted direct sentence.")
        truth = Decimal(VALUES[metric][owner[1]])
        sid = accuracy_id if metric == "accuracy" else latency_id
        return "direct", [sid], "entailed" if number == truth else "refuted"

    def _assess(self, packet: dict) -> dict:
        kind, needed, verdict = self._meaning(packet["claim"])
        if verdict in {"matching", "different"}:
            verdict = "entailed" if verdict == "matching" else "refuted"
        if not set(needed) <= self._ids(packet):
            return {"verdict":"insufficient", "reasoning_type":"uncertain",
                    "needed_source_ids":[], "witnesses":[],
                    "reasoning_summary":"A required toy-table observation is unavailable."}
        witnesses=[]
        for sid in needed:
            metric=self.metrics[sid]
            witnesses.append({"source_id":sid,"locator":"Rows A and B, " + metric + " column",
                "observation":f"A has {VALUES[metric]['A']} {UNITS[metric]}; B has {VALUES[metric]['B']} {UNITS[metric]}."})
        return {"verdict":verdict,"reasoning_type":kind if verdict=="refuted" else "uncertain",
                "needed_source_ids":needed,"witnesses":witnesses,
                "reasoning_summary":"The located fictional table readings " +
                    ("contradict the asserted value or joint relation." if verdict=="refuted"
                     else "support the asserted value or joint relation.")}

    def __call__(self, payload: dict) -> dict:
        self.calls += 1
        user=payload["messages"][1]["content"]
        data=json.loads(user if isinstance(user,str) else user[0]["text"])
        schema_name=payload.get("response_format",{}).get("json_schema",{}).get("name","")
        system=payload["messages"][0]["content"]
        properties=payload.get("response_format",{}).get("json_schema",{}).get("schema",{}).get("properties",{})
        result=self._respond(data,schema_name,system,properties)
        return {"model":payload["model"],"choices":[{"finish_reason":"stop",
                "message":{"role":"assistant","content":json.dumps(result)}}],
                "usage":{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}}

    def _respond(self, data: dict, schema_name: str, system: str, properties: dict) -> dict:
        if "visual_id" in data and "top_k_facts" in data:
            metric=self._bind(data["visual_id"])
            return {"visual_type":"table","observations":[{
                "statement":f"{owner} has {value} {UNITS[metric]} {metric} on D1 under protocol P.",
                "kind":"measurement","locator":f"row {owner}, column {metric}",
                "score":(5 if owner=="A" else 4) if metric=="accuracy" else (4 if owner=="A" else 3),
                "reading_status":"clear","entity":owner,"metric":metric,
                "conditions":{"dataset":"D1","protocol":"P"},
                "value":{"raw":value,"unit":UNITS[metric],"precision":"exact_as_displayed"}}
                for owner,value in VALUES[metric].items()]}
        if "probes" in data:
            checks=[]
            for probe in data["probes"]:
                owner=re.search(r"row\s+(A|B)\b",probe["locator"])[1]
                metric="accuracy" if "accuracy" in probe["locator"] else "latency"
                checks.append({"probe_id":probe["probe_id"],"status":"clear",
                               "raw":VALUES[metric][owner],"unit":UNITS[metric]})
            return {"checks":checks}
        if "sources" in data and "top_k_facts" in data:
            quote="All measurements use protocol P on dataset D1."
            source=next((s for s in data["sources"] if quote in s["text"]),None)
            return {"facts":[] if source is None else [{"source_id":source["source_id"],
                "kind":"experimental_context","quote":quote,"score":3}]}
        if "visual_facts" in data and "text_facts" in data and "max_links" in data:
            return {"links":[{"visual_fact_id":f["fact_id"],
                "text_fact_ids":[data["text_facts"][0]["fact_id"]],"relation":"defines_scope"}
                for f in data["visual_facts"]] if data["text_facts"] else []}
        if "number_of_candidates" in data:
            facts=data["facts"]
            if data["reasoning_type"]!="direct":
                raise RuntimeError("The scripted writer expects local compound planning.")
            return {"candidates":[{"claim":facts[0]["statement"],
                "used_fact_ids":[f["fact_id"] for f in facts],"used_derived_value_ids":[]}]}
        if "declared_reasoning_type" in data:
            assessed=self._assess(data)
            if "full-evidence" in system.casefold() or schema_name=="stage6_verification":
                return {"entailment":"yes" if assessed["verdict"]=="entailed" else "no",
                        "visual_needed":"yes","reasoning_type_valid":"yes","conflict":"no"}
            return {"status":"insufficient" if assessed["verdict"]=="insufficient" else "sufficient"}
        if schema_name.endswith("parent_plan_recovery"):
            parent=data["parent_plan"]
            if parent["reasoning_type"]!="parallel":
                raise RuntimeError("No scripted slot recovery for this type.")
            branches=[]
            selectors={"accuracy":"the highest-accuracy method on D1 under protocol P",
                       "latency":"the lowest-latency method on D1 under protocol P"}
            for fact in parent["facts"]:
                metric=fact["metric"]
                branches.append({"fact_ids":[fact["fact_id"]],"value":"A","members":[],
                    "unit":"","locator":"row A, "+metric+" column","selector":selectors[metric]})
            frame={"prefix":"The highest-accuracy method and the lowest-latency method on D1 under protocol P have ",
                   "suffix":" identities."}
            return {"relations":[{"family":"identity","description":"Compare identities of the two independently selected methods.",
                    "branches":branches,"frame":frame}],"reason":"Toy table extrema both identify A."}
        if "counterfactual_plans" in data:
            parent=data["parent_plan"];rtype=parent["reasoning_type"];items=[]
            facts={f["fact_id"]:f for f in parent["facts"]}
            for plan in data["counterfactual_plans"]:
                if rtype=="sequential":
                    prefix="Among A and B on D1 under protocol P, the method with the higher accuracy has latency "
                    suffix=" ms."
                elif rtype=="analytical":
                    calc=plan["correct_calculation"]
                    left,right=[facts[f] for f in calc["operand_fact_ids"]]
                    prefix=f"On D1 under protocol P, the {left['metric']} difference of {left['entity']} minus {right['entity']} is "
                    unit="percentage points" if left["metric"]=="accuracy" else "ms"
                    suffix=" "+unit+"."
                else:
                    f=facts[plan["counterfactual"]["target_fact_ids"][0]]
                    prefix=f"On D1 under protocol P, {f['entity']} has "
                    suffix=f" {f['value']['unit']} {f['metric']}."
                items.append({"plan_id":plan["plan_id"],"prefix":prefix,"suffix":suffix,
                              "used_fact_ids":parent["fact_ids"]})
            return {"candidates":items}
        if "claim" in data and "sources" in data:
            assessed=self._assess(data)
            relation={"refuted":"contradicts_claim","entailed":"supports_claim",
                      "insufficient":"missing_evidence","uncertain":"ambiguous_evidence"}[assessed["verdict"]]
            if "relation" in properties:
                response={"relation":relation}
                if "b" in properties:response["b"]=assessed["reasoning_summary"]
                if "w" in properties:
                    indices={s["source_id"]:i for i,s in enumerate(data["sources"])}
                    response["w"]=[{"s":indices[w["source_id"]],"l":w["locator"],"o":w["observation"]}
                                    for w in assessed["witnesses"]]
                if "proof" in properties:
                    response["proof"]={"direct":"single_observation","parallel":"independent_premises",
                        "sequential":"dependent_lookup","analytical":"calculation_or_rule",
                        "uncertain":"not_applicable"}[assessed["reasoning_type"]]
                return response
            if "ablation" in schema_name:return {"verdict":assessed["verdict"]}
            return assessed
        raise RuntimeError("Unsupported scripted request; use live mode for other inputs.")


def make_demo_clients(visuals: list[dict]) -> tuple[VLLMChatClient,VLLMChatClient]:
    transport=ScriptedToyTransport(visuals)
    transport.visuals_by_metric={m:next(v for v in visuals if v.get("latex_label")=="tab:"+m)
                                 for m in VALUES}
    clients=tuple(VLLMChatClient(resolved_model="scripted-demo-"+role,
        supports_images=role=="vision",requester=transport,retries=0)
        for role in ("text","vision"))
    return clients
