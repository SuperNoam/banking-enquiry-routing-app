"""Validated, read-only BANKING77 analysis tools for the API agent."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

import pandas as pd
from jsonschema import Draft202012Validator

from banking77.app_data import category_counts, representatives
from banking77.common import ROOT, clean, read_json
from banking77.data import DEVELOPMENT_SPLITS, duplicate_counts, load_intents
from banking77.group_snapshot import GroupSnapshot
from banking77.models import EnquiryTooLong, Router

GROUP_FILTERS = ("method", "k", "cluster_id")
SOURCE_COLUMNS = ["source_id", "text", "source_file", "source_csv_line"]


class ToolError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def object_schema(properties, required):
    return {"type": "object", "properties": properties, "required": required,
            "additionalProperties": False}


def largest_confusions(metrics):
    """Find the off-diagonal confusion pairs tied for the largest count, so the model need not scan the matrix."""
    order, matrix = metrics["category_order"], metrics["confusion_matrix"]
    pairs = [(count, order[i], order[j]) for i, row in enumerate(matrix) for j, count in enumerate(row) if i != j]
    largest = max((count for count, _, _ in pairs), default=0)
    return {"count": largest, "n": metrics["n"],
            "pairs": [{"true_intent": recorded, "predicted_intent": predicted}
                      for count, recorded, predicted in pairs if largest > 0 and count == largest]}


def choice_schema(values, kind="string"):
    return {"type": kind, "enum": list(values)}


class AnalysisTools:
    def __init__(self, root=ROOT, *, groups=None):
        self.root = Path(root)
        self._groups = groups
        self.config = read_json(self.root / "config/config.json")
        self.categories = self.config["category_order"]
        self.names = load_intents(self.root / "config/intents.json")["label_to_display"]
        self.model_ids = self.config["model_ids"]
        self.clustering = self.config["clustering"]
        self.settings = {
            "categories": {label: self.names[label] for label in self.categories},
            "model_ids": self.model_ids,
            "route_model_id": self.config["route_model_id"],
            "development_subsets": list(DEVELOPMENT_SPLITS),
            "clustering": {key: self.clustering[key] for key in ["methods", "counts", "default"]},
            "run_id": self.config["run_id"],
        }
        self.registry = {
            "get_data_summary": self.get_data_summary,
            "predict_enquiry": self.predict_enquiry,
            "get_metrics": self.get_metrics,
            "get_cluster": self.get_cluster,
            "find_examples": self.find_examples,
        }
        self.definitions = self._definitions()
        self.validators = {
            item["name"]: Draft202012Validator(item["parameters"]) for item in self.definitions
        }
        self.router = None

    def _definitions(self):
        split = choice_schema(DEVELOPMENT_SPLITS)
        model = choice_schema(self.model_ids.values())
        category = choice_schema(self.categories)
        group = {
            "method": choice_schema(self.clustering["methods"]),
            "k": choice_schema(self.clustering["counts"], "integer"),
            "cluster_id": {"type": "integer", "minimum": 0,
                           "description": "Zero-based group ID, smaller than k."},
        }
        filters = object_schema({"model_id": model, "true_intent": category,
                                 "predicted_intent": category, **group}, [])
        filters["description"] = (
            "Use {} for unfiltered messages. Category filters require model_id. "
            "A group filter requires method, k, and cluster_id together and split=fit. "
            "All supplied filters must match."
        )
        return [
            {"name": "get_data_summary",
             "description": "Read subset counts and text lengths. Report duplicate counts separately. "
                            "subset_audit covers only the requested split. training_audit covers all three "
                            "development splits together, including the overall pre-split exclusions.",
             "parameters": object_schema({"split": split}, ["split"])},
            {"name": "predict_enquiry",
             "description": "Classify the complete enquiry using the saved Route model and review rule. "
                            "If it exceeds the token limit, ask the manager to shorten it. Never trim it yourself.",
             "parameters": object_schema({"text": {"type": "string", "minLength": 1,
                                                   "maxLength": 20000, "pattern": r"\S"}}, ["text"])},
            {"name": "get_metrics",
             "description": "Read saved scores, category order, confusion counts, and available confidence and review results. "
                            "largest_confusions lists every recorded/predicted pair tied for the largest off-diagonal count, "
                            "using the category IDs that find_examples accepts.",
             "parameters": object_schema({"split": split, "model_id": model}, ["model_id", "split"])},
            {"name": "get_cluster",
             "description": "Inspect one saved seed-0 fit group, its representatives and grouping quality. "
                            "Cite the full run ID including its @version.",
             "parameters": object_schema(group, list(GROUP_FILTERS))},
            {"name": "find_examples",
             "description": "Find development messages matching every supplied filter. Returns at most five examples.",
             "parameters": object_schema({"split": split, "filters": filters,
                                          "limit": {"type": "integer", "minimum": 1, "maximum": 5}},
                                         ["split", "filters", "limit"])},
        ]

    def _validate(self, name, arguments):
        error = next(self.validators[name].iter_errors(arguments), None)
        if error is None:
            return
        field = error.path[-1] if error.path else "arguments"
        if field == "split":
            raise ToolError("INVALID_SPLIT", "Choose fit, selection, or calibration. Official test is unavailable to the agent.")
        if field == "model_id":
            raise ToolError("INVALID_MODEL", "Choose an exact model ID from the project settings.")
        if field == "text":
            raise ToolError("INVALID_ARGUMENTS", "Enter a nonempty enquiry of up to 20,000 characters.")
        raise ToolError("INVALID_ARGUMENTS", f"Invalid {field}. Follow the input schema for {name}.")

    def _validate_group(self, k, cluster_id):
        if type(k) is not int or type(cluster_id) is not int or not 0 <= cluster_id < k:
            raise ToolError("INVALID_GROUP", "Provide integer k and a group ID from 0 through k minus 1.")

    def _csv(self, path):
        return pd.read_csv(self.root / path, keep_default_na=False)

    def _partition(self, path, split):
        rows = self._csv(path)
        if not rows.split.eq(split).all() or not rows.source_id.astype(str).str.fullmatch(r"train_\d+").all():
            raise ToolError("INVALID_ARTIFACT", "The saved file contains rows outside its development subset.")
        return rows

    def _model_run(self, model_id, split):
        return f"{self.settings['run_id']}:{model_id}:{split}"

    def _data_run(self, split):
        return f"{self.settings['run_id']}:data:{split}"

    @cached_property
    def groups(self):
        return self._groups if self._groups is not None else GroupSnapshot(self.root)

    def get_data_summary(self, split):
        self._validate("get_data_summary", {"split": split})
        rows = self._partition(f"data/development/{split}.csv", split)
        if not rows.category.isin(self.categories).all():
            raise ToolError("INVALID_ARTIFACT", "The saved subset contains an unrecognised category.")
        audit = read_json(self.root / "data/development_summary.json")
        lengths = {
            unit: rows[column].agg(["min", "median", "mean", "max"]).to_dict()
            for unit, column in [("words", "word_count"), ("characters", "char_length")]
        }
        return clean({
            "split": split, "run_id": self._data_run(split), "n": len(rows),
            "category_counts": rows.category.value_counts().reindex(self.categories, fill_value=0).to_dict(),
            "text_lengths": lengths,
            "subset_audit": {"scope": split, "n": len(rows), **duplicate_counts(rows)},
            "training_audit": {
                "scope": "all development subsets (fit, selection, calibration)",
                "n": audit["retained_train_rows"],
                **{key: audit[key] for key in ("duplicate_groups_retained", "messages_in_duplicate_groups",
                                              "extra_duplicate_instances", "conflicting_groups_excluded",
                                              "conflicting_rows_excluded")},
            },
        })

    def get_router(self):
        """Share the saved classifier between the UI and the prediction tool."""
        if self.router is None:
            self.router = Router(self.root)
        return self.router

    def predict_enquiry(self, text):
        self._validate("predict_enquiry", {"text": text})
        try:
            return self.get_router().predict(text)
        except EnquiryTooLong as error:
            raise ToolError("ENQUIRY_TOO_LONG", str(error)) from error

    def get_metrics(self, model_id, split):
        self._validate("get_metrics", {"model_id": model_id, "split": split})
        result = read_json(self.root / f"results/development/{split}/{model_id}.json")
        if (result["model_id"], result["split"], result["run_id"], result["category_order"]) != (
                model_id, split, self._model_run(model_id, split), self.categories):
            raise ToolError("INVALID_ARTIFACT", "The saved metrics do not match the requested model and subset.")
        return {**result, "largest_confusions": largest_confusions(result)}

    def get_cluster(self, method, k, cluster_id):
        self._validate("get_cluster", {"method": method, "k": k, "cluster_id": cluster_id})
        self._validate_group(k, cluster_id)
        run = self.groups.run(f"{method}_k{k}_seed0")
        run_id = run.run_id.iloc[0]
        quality = self.groups.quality
        quality = quality[quality.method.eq(method) & quality.k.eq(k) & quality.run_id.eq(run_id)]
        if len(quality) != 1:
            raise ToolError("RESULT_UNAVAILABLE", "The requested grouping quality results are unavailable.")
        members = run[run.cluster_id.eq(cluster_id)]
        examples = representatives(self.groups.fit, run, method, k, cluster_id)
        if examples.text.isna().any():
            raise ToolError("INVALID_ARTIFACT", "A group representative is missing from the fit subset.")
        counts = category_counts(members, self.categories, self.names)
        return clean({
            "split": "fit", "method": method, "k": k, "seed": 0, "cluster_id": cluster_id,
            "run_id": run_id, "size": len(members),
            "category_counts": dict(zip(counts.category, counts["count"])),
            "representatives": examples[SOURCE_COLUMNS + ["category", "representative_score"]].to_dict("records"),
            "quality": quality.iloc[0].to_dict(),
        })

    def find_examples(self, split, filters, limit):
        self._validate("find_examples", {"split": split, "filters": filters, "limit": limit})
        if type(limit) is not int:
            raise ToolError("INVALID_ARGUMENTS", "The example limit must be an integer from 1 to 5.")
        model_id = filters.get("model_id")
        category_filters = {key: filters[key] for key in ("true_intent", "predicted_intent") if key in filters}
        group_filters = {key: filters[key] for key in GROUP_FILTERS if key in filters}
        if category_filters and model_id is None:
            raise ToolError("INVALID_FILTERS", "Recorded and predicted category filters require model_id.")
        if group_filters:
            if split != "fit" or len(group_filters) != len(GROUP_FILTERS):
                raise ToolError("INVALID_FILTERS", "Group filters require method, k, and cluster_id together on fit data.")
            self._validate_group(group_filters["k"], group_filters["cluster_id"])

        if model_id is None:
            rows = self.groups.fit if group_filters else self._partition(f"data/development/{split}.csv", split)
            columns = SOURCE_COLUMNS + ["category"]
            run_ids = [self._data_run(split)]
        else:
            rows = self._partition(f"results/development/{split}/predictions.csv", split)
            rows = rows[rows.model_id.eq(model_id)]
            if rows.empty:
                raise ToolError("RESULT_UNAVAILABLE", "Predictions for this model and subset are unavailable.")
            run_id = self._model_run(model_id, split)
            if not rows.run_id.eq(run_id).all():
                raise ToolError("INVALID_ARTIFACT", "The saved predictions do not match the requested run.")
            columns = SOURCE_COLUMNS + ["true_intent", "predicted_intent", "confidence", "status"]
            run_ids = [run_id]
            for key, value in category_filters.items():
                rows = rows[rows[key].eq(value)]
        if group_filters:
            method, k, cluster_id = (group_filters[key] for key in GROUP_FILTERS)
            grouping = self.groups.run(f"{method}_k{k}_seed0")
            rows = rows[rows.source_id.isin(grouping[grouping.cluster_id.eq(cluster_id)].source_id)]
            run_ids.append(grouping.run_id.iloc[0])

        examples = rows.sort_values("source_id").head(limit)[columns].to_dict("records")
        return clean({"split": split, "model_id": model_id, "filters": filters,
                      "run_ids": run_ids, "match_count": len(rows), "examples": examples})

    def _context(self, name, arguments):
        if not isinstance(arguments, dict):
            return {}
        split = arguments.get("split")
        if name == "get_cluster":
            split = "fit"
        if name == "predict_enquiry":
            split = "new_enquiry"
        filters = arguments.get("filters")
        model_id = arguments.get("model_id")
        if isinstance(filters, dict):
            model_id = filters.get("model_id")
        if name == "predict_enquiry":
            model_id = self.settings["route_model_id"]
        context = {key: value for key, value in (("split", split), ("model_id", model_id))
                   if isinstance(value, str)}
        if split in DEVELOPMENT_SPLITS and model_id in self.model_ids.values():
            context["run_id"] = self._model_run(model_id, split)
        return context

    def invoke(self, name, arguments):
        """Dispatch only registered functions and return a JSON-compatible result."""
        context = self._context(name, arguments)
        try:
            if not isinstance(name, str) or name not in self.registry:
                raise ToolError("UNKNOWN_TOOL", "Choose one of the five registered tools.")
            self._validate(name, arguments)
            return {"ok": True, "data": self.registry[name](**arguments)}
        except ToolError as error:
            return {"ok": False, "error": {"code": error.code, "message": str(error)}, **context}
        except FileNotFoundError:
            message = "A required saved project file is missing."
            if name == "predict_enquiry" and self.config["chosen_method"] == "encoder":
                message += " Run python -m scripts.download_models to install the pinned encoder if its files are missing."
            return {"ok": False, "error": {"code": "RESULT_UNAVAILABLE", "message": message}, **context}
        except (OSError, ValueError, KeyError, RuntimeError, ImportError):
            return {"ok": False, "error": {"code": "RESULT_UNAVAILABLE",
                                           "message": "The saved project result could not be loaded or computed."}, **context}
