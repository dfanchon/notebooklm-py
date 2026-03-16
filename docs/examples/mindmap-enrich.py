#!/usr/bin/env python3
"""Generate an enriched mind map JSON for a notebook.

Workflow:
1. Clean all studio artifacts in the notebook (including existing mind maps)
2. Generate a new mind map
3. Retrieve the mind map JSON
4. For each node in the mind map, generate a description via chat and enrich JSON
5. Print and optionally save the enriched JSON

Important:
- NotebookLM does not expose a public RPC to "click a node" programmatically.
- This script approximates that behavior by asking NotebookLM chat to describe each node.

Usage:
    python docs/examples/mindmap-enrich.py --notebook-id <NOTEBOOK_ID>
    python docs/examples/mindmap-enrich.py --notebook-id <NOTEBOOK_ID> --output ./mindmap.json
    python docs/examples/mindmap-enrich.py --notebook-id <NOTEBOOK_ID> --prompt-file ./my-prompt.txt
    python docs/examples/mindmap-enrich.py --notebook-id <NOTEBOOK_ID> --max-nodes 5
    python docs/examples/mindmap-enrich.py --notebook-id <NOTEBOOK_ID> --chat-config-file ./chat.yaml

Prompt templates:
    Store prompt files under docs/examples/prompts/.
    Supported placeholders:
      - __NODE_NAME__
      - __NODE_PATH__

Chat profile templates:
    Store YAML files under docs/examples/prompts/.
    Supported keys:
      - mode: "default" | "learning-guide" | "concise" | "detailed"
      - response_length: "default" | "longer" | "shorter"
      - persona: custom persona text (uses ChatGoal.CUSTOM)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from notebooklm import (
        ArtifactType,
        ChatGoal,
        ChatMode,
        ChatResponseLength,
        NotebookLMClient,
    )
except ModuleNotFoundError:
    # Allow running this script directly from the repo without installation:
    #   python docs/examples/mindmap-enrich.py ...
    repo_root = Path(__file__).resolve().parents[2]
    src_path = repo_root / "src"
    if src_path.exists():
        sys.path.insert(0, str(src_path))
        from notebooklm import (
            ArtifactType,
            ChatGoal,
            ChatMode,
            ChatResponseLength,
            NotebookLMClient,
        )
    else:
        raise

DEFAULT_PROMPT_FILE = Path(__file__).resolve().parent / "prompts" / "node-description-prompt.txt"
DEFAULT_CHAT_CONFIG_FILE = (
    Path(__file__).resolve().parent / "prompts" / "chat-config-default.yaml"
)


@dataclass
class StepResult:
    """Structured result for each execution step."""

    ok: bool
    details: str


@dataclass
class ChatProfile:
    """Chat profile loaded from YAML template."""

    mode: str | None = None
    response_length: str | None = None
    persona: str | None = None


def log_step_start(step_no: int, title: str) -> None:
    print(f"\n[{step_no}] {title}")
    print("-" * (len(title) + 4))


def log_ok(message: str) -> None:
    print(f"  [OK] {message}")


def log_warn(message: str) -> None:
    print(f"  [WARN] {message}")


def log_err(message: str) -> None:
    print(f"  [ERROR] {message}")


def load_prompt_template(prompt_file: Path) -> str:
    """Load node-description prompt template from file."""
    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")
    content = prompt_file.read_text(encoding="utf-8").strip()
    if not content:
        raise ValueError(f"Prompt file is empty: {prompt_file}")
    return content


def load_chat_profile(chat_config_file: Path) -> ChatProfile:
    """Load chat profile configuration from YAML file."""
    if not chat_config_file.exists():
        raise FileNotFoundError(f"Chat config file not found: {chat_config_file}")

    if chat_config_file.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError(
            "Chat config must be a YAML file (.yaml or .yml). "
            f"Got: {chat_config_file.name}"
        )

    try:
        import yaml
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "PyYAML is required for --chat-config-file. Install with: pip install pyyaml"
        ) from exc

    try:
        data = yaml.safe_load(chat_config_file.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in chat config file: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("Chat config root must be a YAML mapping/object.")

    mode = data.get("mode")
    response_length = data.get("response_length")
    persona = data.get("persona")

    if mode is not None and not isinstance(mode, str):
        raise ValueError("'mode' must be a string if provided.")
    if response_length is not None and not isinstance(response_length, str):
        raise ValueError("'response_length' must be a string if provided.")
    if persona is not None and not isinstance(persona, str):
        raise ValueError("'persona' must be a string if provided.")

    return ChatProfile(
        mode=mode.strip() if isinstance(mode, str) else None,
        response_length=response_length.strip() if isinstance(response_length, str) else None,
        persona=persona.strip() if isinstance(persona, str) else None,
    )


def resolve_chat_config_file(value: str | None) -> Path | None:
    """Resolve chat config CLI value to a concrete file path.

    Supports shortcut values:
    - "default" -> docs/examples/prompts/chat-config-default.yaml
    """
    if not value:
        return None

    if value.strip().lower() == "default":
        return DEFAULT_CHAT_CONFIG_FILE

    return Path(value).expanduser().resolve()


async def apply_chat_profile(
    client: NotebookLMClient,
    notebook_id: str,
    profile: ChatProfile,
) -> StepResult:
    """Apply chat profile to notebook chat settings."""
    log_step_start(0, "Apply chat profile")

    mode_map = {
        "default": ChatMode.DEFAULT,
        "learning-guide": ChatMode.LEARNING_GUIDE,
        "concise": ChatMode.CONCISE,
        "detailed": ChatMode.DETAILED,
    }
    length_map = {
        "default": ChatResponseLength.DEFAULT,
        "longer": ChatResponseLength.LONGER,
        "shorter": ChatResponseLength.SHORTER,
    }

    try:
        if profile.persona:
            length = length_map.get(profile.response_length or "default")
            if length is None:
                return StepResult(
                    False,
                    "Invalid response_length in profile. Use default/longer/shorter.",
                )
            await client.chat.configure(
                notebook_id,
                goal=ChatGoal.CUSTOM,
                response_length=length,
                custom_prompt=profile.persona,
            )
            if profile.mode:
                log_warn("Both 'persona' and 'mode' provided; using persona (custom goal).")
            return StepResult(
                True,
                f"Applied custom persona profile (response_length={profile.response_length or 'default'}).",
            )

        if profile.mode:
            mode = mode_map.get(profile.mode)
            if mode is None:
                return StepResult(
                    False,
                    "Invalid mode in profile. Use default/learning-guide/concise/detailed.",
                )
            await client.chat.set_mode(notebook_id, mode)
            return StepResult(True, f"Applied mode profile: {profile.mode}.")

        if profile.response_length:
            length = length_map.get(profile.response_length)
            if length is None:
                return StepResult(
                    False,
                    "Invalid response_length in profile. Use default/longer/shorter.",
                )
            await client.chat.configure(
                notebook_id,
                goal=ChatGoal.DEFAULT,
                response_length=length,
            )
            return StepResult(
                True,
                f"Applied response_length profile: {profile.response_length}.",
            )

        return StepResult(True, "No chat profile values set; skipped.")
    except Exception as exc:
        return StepResult(False, f"Failed to apply chat profile: {exc}")


def _extract_mind_map_content(raw_item: list[Any]) -> dict[str, Any]:
    """Parse mind map JSON from raw note/mind-map item."""
    if len(raw_item) < 2:
        raise ValueError("Mind map item is missing content.")

    content: str | None = None
    payload = raw_item[1]
    if isinstance(payload, str):
        content = payload
    elif isinstance(payload, list) and len(payload) > 1 and isinstance(payload[1], str):
        content = payload[1]

    if not content:
        raise ValueError("Mind map content is empty or invalid.")

    parsed = json.loads(content)
    if not isinstance(parsed, dict):
        raise ValueError("Mind map JSON root is not an object.")
    return parsed


def _iter_nodes(
    node: dict[str, Any],
    path: list[str] | None = None,
) -> list[tuple[dict[str, Any], list[str]]]:
    """Return a flattened list of (node, path) tuples for tree traversal."""
    if path is None:
        path = []

    label = str(node.get("name") or node.get("label") or "Untitled Node")
    current_path = [*path, label]
    items: list[tuple[dict[str, Any], list[str]]] = [(node, current_path)]

    children = node.get("children", [])
    if isinstance(children, list):
        for child in children:
            if isinstance(child, dict):
                items.extend(_iter_nodes(child, current_path))
    return items


async def step_1_clean_artifacts(client: NotebookLMClient, notebook_id: str) -> StepResult:
    """Delete all artifacts, including mind maps stored in notes."""
    log_step_start(1, "Clean all studio artifacts")
    deleted = 0
    failed = 0

    try:
        artifacts = await client.artifacts.list(notebook_id)
        log_ok(f"Found {len(artifacts)} artifact(s).")
    except Exception as exc:
        log_err(f"Failed to list artifacts: {exc}")
        return StepResult(False, f"list failed: {exc}")

    for artifact in artifacts:
        try:
            if artifact.kind == ArtifactType.MIND_MAP:
                await client.notes.delete_mind_map(notebook_id, artifact.id)
                deleted += 1
                log_ok(f"Deleted mind map: {artifact.id}")
            else:
                await client.artifacts.delete(notebook_id, artifact.id)
                deleted += 1
                log_ok(f"Deleted {artifact.kind.value}: {artifact.id}")
        except Exception as exc:
            failed += 1
            log_warn(f"Could not delete {artifact.id} ({artifact.kind.value}): {exc}")

    if failed > 0:
        return StepResult(
            False,
            f"Deleted {deleted} artifact(s), {failed} deletion(s) failed.",
        )
    return StepResult(True, f"Deleted {deleted} artifact(s).")


async def step_2_generate_mind_map(
    client: NotebookLMClient,
    notebook_id: str,
) -> tuple[StepResult, str | None]:
    """Generate a fresh mind map and return note_id."""
    log_step_start(2, "Create a new mind map")
    try:
        result = await client.artifacts.generate_mind_map(notebook_id)
    except Exception as exc:
        log_err(f"Mind map generation failed: {exc}")
        return StepResult(False, f"generation failed: {exc}"), None

    note_id = result.get("note_id")
    if not note_id:
        log_err("Mind map was generated but no note_id was returned.")
        return StepResult(False, "missing note_id"), None

    log_ok(f"Mind map generated and stored as note_id={note_id}")
    return StepResult(True, f"note_id={note_id}"), str(note_id)


async def step_3_get_mind_map_json(
    client: NotebookLMClient,
    notebook_id: str,
    note_id: str | None,
) -> tuple[StepResult, dict[str, Any] | None]:
    """Retrieve the generated mind map JSON."""
    log_step_start(3, "Get the mind map JSON")
    try:
        mind_maps = await client.notes.list_mind_maps(notebook_id)
    except Exception as exc:
        log_err(f"Failed to list mind maps: {exc}")
        return StepResult(False, f"list mind maps failed: {exc}"), None

    if not mind_maps:
        log_err("No mind map found in notebook.")
        return StepResult(False, "no mind map found"), None

    selected: list[Any] | None = None
    if note_id:
        selected = next((mm for mm in mind_maps if len(mm) > 0 and mm[0] == note_id), None)

    if selected is None:
        selected = mind_maps[0]
        fallback_id = selected[0] if len(selected) > 0 else "unknown"
        log_warn(f"Requested note_id not found; using first available mind map ({fallback_id}).")

    try:
        mind_map_json = _extract_mind_map_content(selected)
    except Exception as exc:
        log_err(f"Failed to parse mind map JSON: {exc}")
        return StepResult(False, f"parse failed: {exc}"), None

    root_name = mind_map_json.get("name") or mind_map_json.get("label") or "unknown"
    log_ok(f"Mind map JSON loaded. Root node: {root_name}")
    return StepResult(True, "mind map JSON loaded"), mind_map_json


def _build_source_url_map(sources: list[Any]) -> dict[str, str]:
    """Build a title→url lookup dict from source list (skips sources without URLs)."""
    return {src.title: src.url for src in sources if src.title and src.url}


_SOURCE_REF_RE = re.compile(r"^(\[S?\d+\] - )(.+)$", re.MULTILINE)


def _replace_source_refs(description: str, source_url_map: dict[str, str]) -> str:
    """Replace '[Sx] - Title' lines with '[Sx] - [Title](url)' where a URL is known."""
    if not source_url_map:
        return description

    def replacer(m: re.Match) -> str:
        prefix, title = m.group(1), m.group(2).strip()
        url = source_url_map.get(title)
        if url:
            return f"{prefix}[{title}]({url})"
        return m.group(0)

    return _SOURCE_REF_RE.sub(replacer, description)


async def step_4_enrich_nodes(
    client: NotebookLMClient,
    notebook_id: str,
    mind_map: dict[str, Any],
    prompt_template: str,
    max_nodes: int | None = None,
    source_url_map: dict[str, str] | None = None,
) -> StepResult:
    """Generate description for each node and enrich JSON in-place."""
    log_step_start(4, "Enrich each node with generated description")

    all_node_items = _iter_nodes(mind_map)
    node_items = all_node_items[:max_nodes] if max_nodes is not None else all_node_items
    log_ok(f"Found {len(all_node_items)} node(s) in mind map.")
    if max_nodes is not None:
        log_warn(f"Limiting enrichment to first {len(node_items)} node(s) (--max-nodes={max_nodes}).")
    else:
        log_ok(f"Enriching all {len(node_items)} node(s).")

    success = 0
    failed = 0

    for idx, (node, path) in enumerate(node_items, start=1):
        node_name = path[-1] if path else "Untitled Node"
        path_str = " > ".join(path)
        prompt = (
            prompt_template.replace("__NODE_PATH__", path_str).replace("__NODE_NAME__", node_name)
        )

        try:
            answer = await client.chat.ask(notebook_id, prompt)
            description = answer.answer.strip()
            if not description:
                raise ValueError("Empty description returned.")
            if source_url_map:
                description = _replace_source_refs(description, source_url_map)
            node["description"] = description
            success += 1
            log_ok(f"[{idx}/{len(node_items)}] Enriched: {node_name}")
        except Exception as exc:
            failed += 1
            node["description_error"] = str(exc)
            log_warn(f"[{idx}/{len(node_items)}] Failed for '{node_name}': {exc}")

    if failed > 0:
        return StepResult(
            False,
            f"Descriptions generated for {success}/{len(node_items)} nodes; {failed} failed.",
        )
    return StepResult(True, f"Descriptions generated for all {success} nodes.")


def step_5_output_json(enriched: dict[str, Any], output: str | None) -> StepResult:
    """Return JSON (stdout) and optional file output."""
    log_step_start(5, "Return enriched JSON")
    rendered = json.dumps(enriched, indent=2, ensure_ascii=False)
    print(rendered)

    if output:
        try:
            with open(output, "w", encoding="utf-8") as f:
                f.write(rendered)
            log_ok(f"Saved enriched JSON to: {output}")
        except Exception as exc:
            log_warn(f"Could not write output file '{output}': {exc}")
            return StepResult(False, f"stdout ok, file write failed: {exc}")

    return StepResult(True, "JSON returned successfully.")


async def run(
    notebook_id: str,
    output: str | None,
    language: str,
    prompt_file: Path,
    max_nodes: int | None,
    chat_config_file: Path | None,
) -> int:
    """Run the full workflow with explicit step reporting."""
    print("=== Mind Map Enrichment Workflow ===")
    print(f"Notebook ID: {notebook_id}")

    try:
        prompt_template = load_prompt_template(prompt_file)
        log_ok(f"Loaded prompt template from: {prompt_file}")
    except Exception as exc:
        log_err(f"Unable to load prompt template: {exc}")
        return 1

    profile: ChatProfile | None = None
    if chat_config_file is not None:
        try:
            profile = load_chat_profile(chat_config_file)
            log_ok(f"Loaded chat profile from: {chat_config_file}")
            persona_preview = (profile.persona or "").replace("\n", " ").strip()
            if len(persona_preview) > 120:
                persona_preview = persona_preview[:117] + "..."
            log_ok(
                "Chat profile values: "
                f"mode={profile.mode or '-'}, "
                f"response_length={profile.response_length or '-'}, "
                f"persona_preview={persona_preview or '-'}"
            )
        except Exception as exc:
            log_err(f"Unable to load chat profile: {exc}")
            return 1

    async with await NotebookLMClient.from_storage() as client:
        # Step 0
        log_step_start(0, f"Force output language to '{language}'")
        try:
            current_lang = await client.settings.get_output_language()
            log_ok(f"Current output language: {current_lang or 'unknown'}")
            await client.settings.set_output_language(language)
            log_ok(f"Output language set to: {language}")
            log_warn(
                "NotebookLM language is a global account setting; this affects all notebooks."
            )
        except Exception as exc:
            log_warn(
                f"Could not set output language to '{language}'. "
                f"Continuing anyway; generated node names may keep current language. Error: {exc}"
            )

        if profile is not None:
            r0 = await apply_chat_profile(client, notebook_id, profile)
            if not r0.ok:
                log_warn(f"Chat profile issue: {r0.details}")
            else:
                log_ok(r0.details)

        # Fetch sources once for URL enrichment
        source_url_map: dict[str, str] = {}
        try:
            sources = await client.sources.list(notebook_id)
            source_url_map = _build_source_url_map(sources)
            log_ok(
                f"Fetched {len(sources)} source(s); "
                f"{len(source_url_map)} have URLs for link enrichment."
            )
        except Exception as exc:
            log_warn(f"Could not fetch sources for URL enrichment; source refs will be plain text. Error: {exc}")

        # Step 1
        r1 = await step_1_clean_artifacts(client, notebook_id)
        if not r1.ok:
            log_warn(f"Step 1 completed with issues: {r1.details}")
        else:
            log_ok(r1.details)

        # Step 2
        r2, note_id = await step_2_generate_mind_map(client, notebook_id)
        if not r2.ok:
            log_err(f"Stopping after Step 2: {r2.details}")
            return 1

        # Step 3
        r3, mind_map = await step_3_get_mind_map_json(client, notebook_id, note_id)
        if not r3.ok or mind_map is None:
            log_err(f"Stopping after Step 3: {r3.details}")
            return 1

        # Step 4
        r4 = await step_4_enrich_nodes(
            client,
            notebook_id,
            mind_map,
            prompt_template,
            max_nodes=max_nodes,
            source_url_map=source_url_map,
        )
        if not r4.ok:
            log_warn(f"Step 4 completed with issues: {r4.details}")
        else:
            log_ok(r4.details)

        # Add script-level metadata
        mind_map["_enrichment_meta"] = {
            "notebook_id": notebook_id,
            "target_language": language,
            "prompt_file": str(prompt_file),
            "max_nodes": max_nodes,
            "chat_config_file": str(chat_config_file) if chat_config_file else None,
            "step_1": r1.details,
            "step_2": r2.details,
            "step_3": r3.details,
            "step_4": r4.details,
            "step_4_success": r4.ok,
            "description_source": "chat.ask per node path (no public node-click RPC available)",
        }

        # Step 5
        r5 = step_5_output_json(mind_map, output)
        if not r5.ok:
            log_warn(f"Step 5 issue: {r5.details}")
            return 1

    print("\n=== Workflow finished ===")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean artifacts, generate mind map, enrich nodes, and return JSON.",
    )
    parser.add_argument(
        "--notebook-id",
        required=True,
        help="Target NotebookLM notebook ID.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save enriched JSON.",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="Output language code for generation (default: en).",
    )
    parser.add_argument(
        "--prompt-file",
        default=str(DEFAULT_PROMPT_FILE),
        help="Path to node-description prompt template file.",
    )
    parser.add_argument(
        "--max-nodes",
        type=int,
        default=None,
        help="Limit enrichment to the first N nodes (default: all nodes).",
    )
    parser.add_argument(
        "--chat-config-file",
        default=None,
        help=(
            "Optional path to chat profile YAML (.yaml/.yml), "
            "or shortcut 'default'. "
            f"Example: {DEFAULT_CHAT_CONFIG_FILE}"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.max_nodes is not None and args.max_nodes <= 0:
            log_err("--max-nodes must be a positive integer.")
            return 2
        prompt_file = Path(args.prompt_file).expanduser().resolve()
        chat_config_file = resolve_chat_config_file(args.chat_config_file)
        return asyncio.run(
            run(
                args.notebook_id,
                args.output,
                args.language,
                prompt_file,
                args.max_nodes,
                chat_config_file,
            )
        )
    except KeyboardInterrupt:
        log_warn("Interrupted by user.")
        return 130
    except Exception as exc:
        log_err(f"Fatal error: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
