"""Separate, local bilingual review packs; no inference or reference promotion.

English is read-only. Bulgarian edits are downloaded as parent-bound corrections
accepted by dataset-review. Temporal correspondence is a review aid, never a claim
of semantic equivalence or acoustic coverage.
"""

from __future__ import annotations

import copy
import html
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

from .artifacts import (
    artifact_path,
    read_json,
    sha256_file,
    utc_now,
    validate_segments,
    write_json,
    write_text,
)
from .dataset import align_references

REVIEW_VERSION = "bilingual-temporal-review-v1"
INITIAL_SCENES = (
    "groundhog-day-02",
    "severance-01",
    "severance-02",
    "the-hateful-eight-03",
    "world-war-z-03",
)


def _identity(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": sha256_file(path)}


def _checked_identity(identity: dict, label: str) -> Path:
    path = Path(identity["path"]).resolve(strict=True)
    if sha256_file(path) != identity.get("sha256"):
        raise ValueError(f"{label} SHA256 does not match its frozen identity")
    return path


def _cues(reference: dict, language: str) -> list[dict]:
    segments = validate_segments(reference.get("segments"))
    if not segments or any(s["start"] < 0 or s["end"] <= s["start"] for s in segments):
        raise ValueError("Review requires nonempty, finite cues with positive duration")
    original = reference.get("cues") or []
    exact_original = len(original) == len(segments) and all(
        all(cue.get(key) == segment[key] for key in ("start", "end", "text"))
        for cue, segment in zip(original, segments)
    )
    result = []
    for index, segment in enumerate(segments):
        source = original[index] if exact_original else {}
        result.append(
            {
                **copy.deepcopy(source),
                **segment,
                "cue_id": f"{language}-segment-{index + 1:04d}",
                "source_cue_id": source.get("cue_id"),
                "source_segment_index": index,
                "boundary_clipped": bool(source.get("boundary_clipped", False)),
                "id_scope": "This exact reference revision; no inferred historical cue identity",
            }
        )
    return result


def temporal_correspondence(english: list[dict], bulgarian: list[dict]) -> dict:
    """Recompute positive-overlap, many-to-many components without reading text."""
    for cues in (english, bulgarian):
        validate_segments(cues)
        ids = [cue["cue_id"] for cue in cues]
        if len(ids) != len(set(ids)):
            raise ValueError("Correspondence cue IDs must be unique within each language")
        if any(c["start"] < 0 or c["end"] <= c["start"] for c in cues):
            raise ValueError("Correspondence requires increasing, nonnegative cue times")
    result = align_references(english, bulgarian)
    result["review_version"] = REVIEW_VERSION
    result["semantic_equivalence_verified"] = False
    result["acoustic_speech_coverage_measured"] = False
    for group in result["groups"]:
        group["uncertain"] = True
        group["uncertainty_reasons"] = [
            "Temporal compatibility only; semantic correspondence requires human review"
        ]
        if len(group["english_cue_ids"]) > 1 or len(group["bulgarian_cue_ids"]) > 1:
            group["uncertainty_reasons"].append(
                "Multiple cues are connected; no one-to-one mapping assumed"
            )
        members = set(group["english_cue_ids"] + group["bulgarian_cue_ids"])
        if any(c.get("boundary_clipped") for c in english + bulgarian if c["cue_id"] in members):
            group["uncertainty_reasons"].append(
                "Boundary-crossing cue text remains complete; in-clip coverage is uncertain"
            )
    result["limitations"] = [
        "Positive temporal overlap proposes correspondence; it does not identify translated words",
        "Unmatched cues remain unmatched; neighboring dialogue is context only",
        "Edited timing can change correspondence without changing semantic equivalence",
        "Clip-boundary text is preserved in full; no text is trimmed or quality tier promoted",
    ]
    return result


def _load_scenes(
    inventory_path: Path, selection_path: Path, output_root: Path
) -> tuple[list[dict], dict]:
    inventory_path, selection_path = inventory_path.resolve(), selection_path.resolve()
    # Phase 2.1's report is the authority for the explicitly frozen inventory and
    # selection. A similarly named inventory or the newest directory is not enough.
    registration_path = inventory_path.parent / "report.json"
    registration = read_json(registration_path)
    if (
        registration.get("kind") != "reviewed_reference_registration"
        or registration.get("status") != "complete"
    ):
        raise ValueError("A complete Phase 2.1 registration must pin the translation inventory")
    for label, actual, identity in (
        ("Inventory", inventory_path, registration["translation_preparation"]),
        ("Reviewed selection", selection_path, registration["selection"]),
    ):
        if _checked_identity(identity, label) != actual:
            raise ValueError(f"{label} path differs from the explicit registration binding")
    inventory, selection = read_json(inventory_path), read_json(selection_path)
    if (
        inventory.get("kind") != "translation_evaluation_preparation"
        or selection.get("kind") != "asr_selection"
    ):
        raise ValueError(
            "Expected the frozen translation preparation inventory and reviewed ASR selection"
        )
    scenes, identities = [], {}
    for sample_id in INITIAL_SCENES:
        matches = [
            scene for scene in inventory.get("scenes", []) if scene.get("sample_id") == sample_id
        ]
        selected = [
            scene for scene in selection.get("samples", []) if scene.get("sample_id") == sample_id
        ]
        if len(matches) != 1 or len(selected) != 1:
            raise ValueError(
                f"Frozen inventory and selection must each contain exactly one {sample_id}"
            )
        scene, row = matches[0], selected[0]
        if scene.get("split") != "development" or row.get("split") != "development":
            raise ValueError("Bilingual development review leaves holdout samples reserved")
        if not scene.get("proposed_translation_scene") or scene.get("scope_confirmation_required"):
            raise ValueError(f"Translation scene scope is not ready: {sample_id}")
        sample_dir = Path(row["sample_directory"]).resolve()
        sample_path = sample_dir / "manifest.json"
        sample = read_json(sample_path)
        if (
            sample.get("kind") != "dataset_sample"
            or sample.get("status") != "complete"
            or sample.get("sample_id") != sample_id
            or sample.get("split") != "development"
        ):
            raise ValueError("Expected the selected complete development sample")
        for path in (
            sample_dir,
            Path(scene["english_source"]["path"]).parent,
            Path(scene["bulgarian_evaluation_reference"]["path"]).parent,
        ):
            if output_root.is_relative_to(path.resolve()):
                raise ValueError(
                    "Review packs must stay outside sample, reference and inference directories"
                )
        english_path = _checked_identity(scene["english_source"], "English reference")
        bulgarian_path = _checked_identity(
            scene["bulgarian_evaluation_reference"], "Bulgarian reference"
        )
        if (
            str(english_path) != str(Path(row["reference_path"]).resolve())
            or row.get("reference_sha256") != scene["english_source"]["sha256"]
        ):
            raise ValueError(
                "Reviewed English selection does not match the frozen translation source"
            )
        english, bulgarian = read_json(english_path), read_json(bulgarian_path)
        for reference, language in ((english, "en"), (bulgarian, "bg")):
            if reference.get("kind") != "reference" or reference.get("language") != language:
                raise ValueError(
                    "Review requires explicit English and Bulgarian reference artifacts"
                )
            if (
                reference.get("quality_tier")
                != scene[
                    "english_source" if language == "en" else "bulgarian_evaluation_reference"
                ]["quality_tier"]
            ):
                raise ValueError("Reference quality tier differs from the frozen inventory")
        if english.get("quality_tier") not in {"human_reviewed_subtitle", "verified_verbatim"}:
            raise ValueError("English review source must already be human reviewed")
        audio = sample["artifacts"]["audio"]
        audio_path = artifact_path(sample_dir, audio["path"])
        if sha256_file(audio_path) != audio["sha256"] or any(
            ref.get("input_identity", {}).get("audio_sha256") != audio["sha256"]
            for ref in (english, bulgarian)
        ):
            raise ValueError("English, Bulgarian and sample audio identities must match")
        bg_identity = sample["artifacts"]["reference_bg"]
        if (
            artifact_path(sample_dir, bg_identity["path"]) != bulgarian_path
            or bg_identity["sha256"] != scene["bulgarian_evaluation_reference"]["sha256"]
        ):
            raise ValueError("Bulgarian reference is not the original sample-bound reference")
        if scene["bulgarian_evaluation_reference"].get("stream") != sample.get("streams", {}).get(
            "bg"
        ):
            raise ValueError("Bulgarian stream identity differs from the sample manifest")
        en_cues, bg_cues = _cues(english, "en"), _cues(bulgarian, "bg")
        duration = sample["selection"]["duration_seconds"]
        if any(c["end"] > duration + 0.001 for c in en_cues + bg_cues):
            raise ValueError("Review cue timing exceeds the selected clip")
        dispute = (
            registration.get("preserved_groundhog_day_02_dispute")
            if sample_id == "groundhog-day-02"
            else None
        )
        scenes.append(
            {
                "sample_id": sample_id,
                "split": "development",
                "english": en_cues,
                "bulgarian": bg_cues,
                "english_source": copy.deepcopy(scene["english_source"]),
                "bulgarian_reference": copy.deepcopy(scene["bulgarian_evaluation_reference"]),
                "audio": {
                    "path": str(audio_path),
                    "sha256": audio["sha256"],
                    "derivation": audio.get("derivation"),
                    "source_stream": sample.get("streams", {}).get("audio"),
                },
                "sample_manifest": _identity(sample_path),
                "media": copy.deepcopy(sample.get("media")),
                "selection": copy.deepcopy(sample["selection"]),
                "clip_duration_seconds": duration,
                "source_scope": copy.deepcopy(scene.get("scope")),
                "english_wording_dispute": copy.deepcopy(dispute),
                "unintelligible_intervals": copy.deepcopy(
                    bulgarian.get("unintelligible_intervals", [])
                ),
                "correspondence": temporal_correspondence(en_cues, bg_cues),
            }
        )
        for path in (sample_path, english_path, bulgarian_path, audio_path):
            identities[str(path)] = sha256_file(path)
    sources = {
        "inventory": _identity(inventory_path),
        "reviewed_selection": _identity(selection_path),
        "registration_report": _identity(registration_path),
        "inputs": identities,
    }
    return scenes, sources


def create_bilingual_review(inventory_path: Path, selection_path: Path, output_root: Path) -> Path:
    """Create a unique five-scene review directory; never alter source artifacts."""
    output_root = output_root.expanduser().resolve()
    scenes, sources = _load_scenes(inventory_path, selection_path, output_root)
    directory = (
        output_root
        / "bilingual-reviews"
        / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12])
    )
    directory.mkdir(parents=True, exist_ok=False)
    pages = []
    for scene in scenes:
        sample_id = scene["sample_id"]
        scene_dir = directory / sample_id
        scene_dir.mkdir()
        metadata = {
            "schema_version": 1,
            "kind": "bilingual_reference_review",
            "review_version": REVIEW_VERSION,
            "created_at": utc_now(),
            **scene,
        }
        write_json(scene_dir / "review.json", metadata)
        write_text(scene_dir / "index.html", _page(metadata, scene_dir))
        pages.append(
            {
                "sample_id": sample_id,
                "page": f"{sample_id}/index.html",
                "review": {
                    "path": f"{sample_id}/review.json",
                    "sha256": sha256_file(scene_dir / "review.json"),
                },
                "page_sha256": sha256_file(scene_dir / "index.html"),
                "english_cues": len(scene["english"]),
                "bulgarian_cues": len(scene["bulgarian"]),
                "correspondence_groups": len(scene["correspondence"]["groups"]),
            }
        )
    links = "".join(
        f'<li><a href="{html.escape(row["page"], quote=True)}">{html.escape(row["sample_id"])}</a> — {row["english_cues"]} English / {row["bulgarian_cues"]} Bulgarian cues</li>'
        for row in pages
    )
    write_text(
        directory / "index.html",
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Bilingual reference review</title><style>body{font:16px system-ui;max-width:70ch;margin:3rem auto;padding:0 1rem;line-height:1.6}a{color:#174c95}a:focus-visible{outline:3px solid #174c95;outline-offset:3px}li{margin:1rem 0}</style><h1>Bilingual reference review</h1><p>Listen to the selected audio, compare read-only reviewed English with editable Bulgarian, and download separate corrections. Original references remain unchanged.</p><ul>'
        + links
        + "</ul><p>Temporal overlap proposes correspondence; it does not verify translation meaning. Bulgarian quality remains unverified until a separate human declaration.</p></html>",
    )
    if any(sha256_file(Path(path)) != digest for path, digest in sources["inputs"].items()):
        raise ValueError("Source artifact changed while preparing bilingual review")
    report = {
        "schema_version": 1,
        "kind": "bilingual_review_preparation",
        "review_version": REVIEW_VERSION,
        "status": "complete",
        "created_at": utc_now(),
        "sources": sources,
        "implementation": _identity(Path(__file__)),
        "scene_ids": list(INITIAL_SCENES),
        "scenes": pages,
        "entrypoint": "index.html",
        "inference_performed": False,
        "quality_promoted": False,
        "limitations": [
            "Local review only; Bulgarian references and corrections remain evaluation-only",
            "Temporal overlap and neighboring text are review aids, not semantic verification",
            "Existing audio is linked read-only; no source media is opened or extracted",
            "Browser drafts are ephemeral until separately downloaded; save each export as a new file",
        ],
    }
    write_json(directory / "report.json", report)
    return directory


def _page(metadata: dict, directory: Path) -> str:
    # JSON script payload cannot close its inert element; source text is inserted
    # using textContent/value only, never interpreted as HTML or JavaScript.
    payload = (
        json.dumps(metadata, ensure_ascii=False, allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    audio_url = html.escape(
        quote(os.path.relpath(metadata["audio"]["path"], directory), safe="/"), quote=True
    )
    return _PAGE.replace("__AUDIO_URL__", audio_url).replace("__PAYLOAD__", payload)


_PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bilingual reference review</title>
<style>
*{box-sizing:border-box}body{font:16px/1.5 system-ui;color:#17212b;background:#fff;max-width:1440px;margin:2rem auto;padding:0 1rem}h1{font-size:1.75rem;line-height:1.2;margin:.7rem 0}h2{font-size:1.2rem;margin:1.5rem 0 .5rem}h3{font-size:1rem;margin:0}.intro{max-width:72ch}a{color:#174c95;text-underline-offset:.2em}a:hover{text-decoration-thickness:2px}.player{position:sticky;top:0;z-index:1;background:#f2f4f6;padding:.75rem;margin:1rem 0}audio{display:block;width:100%}button,input,textarea{font:inherit}button{padding:.55rem .75rem;background:#f2f4f6;color:#17212b;border:1px solid #697785;border-radius:4px;cursor:pointer}button:hover{background:#e0e8ef}button:active{background:#d3deea}button:disabled{opacity:.6;cursor:not-allowed}button.primary{background:#174c95;color:white;border-color:#174c95}button.primary:hover{background:#113b75}:focus-visible{outline:3px solid #174c95;outline-offset:3px}::selection{background:#c9defb;color:#17212b}textarea{display:block;width:100%;min-height:5.5rem;padding:.5rem;border:1px solid #697785;border-radius:3px;line-height:1.45;resize:vertical;caret-color:#174c95}input{padding:.35rem;width:8rem;border:1px solid #697785;border-radius:3px;font-variant-numeric:tabular-nums}label{display:block}.columns{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:2rem}.cue{padding:1rem 0;border-bottom:1px solid #c2cbd3}.cue.active{background:#eef4fc}.cue p{white-space:pre-wrap;margin:.5rem 0;overflow-wrap:anywhere}.cue-meta{display:flex;align-items:center;gap:.5rem;flex-wrap:wrap}.cue-meta strong{margin-right:auto}.time-fields{display:flex;gap:1rem;flex-wrap:wrap;margin:.6rem 0}.mapping,.context{font-size:.9rem;background:#f2f4f6;padding:.65rem;margin:.6rem 0}.mapping p,.context p{margin:.3rem 0}.warning{background:#fff4ce;color:#4b3711;padding:.8rem;margin:1rem 0}.small{font-size:.9rem;color:#3e4d5a}code,pre{overflow-wrap:anywhere;white-space:pre-wrap;font-size:.85rem}details{margin:.8rem 0}summary{cursor:pointer}#status{white-space:pre-wrap;max-width:72ch}#review-notes{min-height:4rem;max-width:72ch}.download-controls{padding:1.5rem 0}.invalid{color:#9c2020;font-weight:600}@media(max-width:780px){body{margin:1rem auto}.columns{grid-template-columns:minmax(0,1fr);gap:0}.player{position:static}.cue-meta button{padding:.55rem}input{width:7rem}}
</style>
<a href="../index.html">All five scenes</a><h1>Bilingual reference review</h1>
<p class="intro"><strong id="sample-id"></strong>. English is read-only. Edit Bulgarian after listening, then download a separate corrections file. Draft edits stay in this page until downloaded.</p>
<div id="dispute" class="warning" hidden></div>
<div class="player"><audio id="audio" controls preload="metadata" src="__AUDIO_URL__"></audio><p class="small">Selected original audio decoded to PCM; no enhancement. Cue times are relative to this clip.</p></div>
<p class="intro">Correspondence uses positive temporal overlap and can join several cues in either language. All mappings require semantic review. Unmatched and boundary-crossing cues remain visible.</p>
<section aria-labelledby="context-heading"><h2 id="context-heading">Selected cue and neighboring dialogue</h2><div id="context" class="context" aria-live="polite">Choose “Review cue” or focus a Bulgarian text field to see its English correspondence and neighboring dialogue.</div></section>
<div class="columns">
<section aria-labelledby="english-heading"><h2 id="english-heading">Reviewed English — read-only</h2><p id="english-tier" class="small"></p><div id="english-cues"></div></section>
<section aria-labelledby="bulgarian-heading"><h2 id="bulgarian-heading">Bulgarian — editable draft</h2><p id="bulgarian-tier" class="small"></p><div id="bulgarian-cues"></div><p><button type="button" id="add-cue">Add Bulgarian cue at playhead</button></p></section>
</div>
<div class="download-controls"><label for="review-notes">Review notes: meaning, omissions, terminology, idioms, timing and unresolved uncertainty</label><textarea id="review-notes"></textarea><p><button id="download" class="primary" type="button">Download separate Bulgarian corrections JSON</button></p><p id="status" role="status">No reference quality change is made by this page. Register a separate human-reviewed revision with dataset-review after completing review.</p></div>
<details><summary>Original reference and source identities</summary><pre id="identities"></pre></details>
<script id="review-data" type="application/json">__PAYLOAD__</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('review-data').textContent);
const audio=document.getElementById('audio'),bgList=document.getElementById('bulgarian-cues');
const status=document.getElementById('status'),deleted=new Set();let nextCue=0,stopAt=null,selectedId=null;
const english=data.english,rows=[];
function el(tag,text,cls){const node=document.createElement(tag);if(text!==undefined)node.textContent=text;if(cls)node.className=cls;return node;}
function seconds(value){return Number(value).toFixed(3);}
function play(start,end){audio.currentTime=Math.max(0,start-.25);stopAt=Math.min(data.clip_duration_seconds,end+.25);audio.play().catch(error=>{status.textContent='Audio playback failed: '+error.message+'. Serve the repository locally if file playback is blocked.';});}
audio.addEventListener('timeupdate',()=>{if(stopAt!==null&&audio.currentTime>=stopAt){audio.pause();stopAt=null;}});
audio.addEventListener('error',()=>{status.textContent='The linked original audio could not be loaded. Serve the repository root locally and keep this review directory in its generated location.';});
document.getElementById('sample-id').textContent=data.sample_id;
document.getElementById('english-tier').textContent='Source quality: '+data.english_source.quality_tier+'. Cue identifiers belong to this exact revision.';
document.getElementById('bulgarian-tier').textContent='Original quality: '+data.bulgarian_reference.quality_tier+'. Editing does not promote it.';
document.getElementById('identities').textContent=JSON.stringify({review_version:data.review_version,english_source:data.english_source,bulgarian_reference:data.bulgarian_reference,audio:data.audio,sample_manifest:data.sample_manifest,media:data.media,selection:data.selection,english_wording_dispute:data.english_wording_dispute},null,2);
if(data.english_wording_dispute){const warning=document.getElementById('dispute');warning.hidden=false;warning.textContent='English wording remains disputed: '+data.english_wording_dispute.wording+'. The existing source is unchanged; review this uncertainty against audio. See '+data.english_wording_dispute.documentation+'.';}
for(const cue of english){
 const article=el('article',undefined,'cue');article.dataset.cueId=cue.cue_id;
 const head=el('div',undefined,'cue-meta');head.append(el('strong',cue.cue_id+' · '+seconds(cue.start)+'–'+seconds(cue.end)+' s'));
 const button=el('button','Play English cue');button.type='button';button.addEventListener('click',()=>play(cue.start,cue.end));head.append(button);article.append(head,el('p',cue.text));
 if(cue.boundary_clipped)article.append(el('p','Boundary-crossing cue: full text retained; in-clip coverage requires review.','small'));
 document.getElementById('english-cues').append(article);
}
function draft(){return rows.map(row=>({cue_id:row.id,source_cue_id:row.original?.source_cue_id??null,start:row.start.value.trim()===''?NaN:Number(row.start.value),end:row.end.value.trim()===''?NaN:Number(row.end.value),text:row.text.value,boundary_clipped:row.original?.boundary_clipped??false})).sort((a,b)=>a.start-b.start||rows.findIndex(r=>r.id===a.cue_id)-rows.findIndex(r=>r.id===b.cue_id));}
function valid(cue){return Number.isFinite(cue.start)&&Number.isFinite(cue.end)&&cue.start>=0&&cue.end>cue.start&&cue.end<=data.clip_duration_seconds+.001;}
function union(spans){const result=[];for(const [start,end] of spans.sort((a,b)=>a[0]-b[0]||a[1]-b[1])){const last=result.at(-1);if(last&&start<=last[1])last[1]=Math.max(last[1],end);else result.push([start,end]);}return result;}
function correspondence(bg){
 const edges=[],neighbors=new Map();
 function link(a,b){if(!neighbors.has(a))neighbors.set(a,new Set());neighbors.get(a).add(b);}
 for(const en of english)for(const cue of bg){const overlap=Math.max(0,Math.min(en.end,cue.end)-Math.max(en.start,cue.start));if(!overlap)continue;link(en.cue_id,cue.cue_id);link(cue.cue_id,en.cue_id);edges.push({english_cue_id:en.cue_id,bulgarian_cue_id:cue.cue_id,overlap_seconds:overlap,english_fraction:overlap/(en.end-en.start),bulgarian_fraction:overlap/(cue.end-cue.start)});}
 const groups=[],visited=new Set(),enIds=new Set(english.map(c=>c.cue_id));
 for(const id of [...neighbors.keys()].sort()){if(visited.has(id))continue;const pending=[id],component=new Set();while(pending.length){const current=pending.pop();if(component.has(current))continue;component.add(current);for(const next of neighbors.get(current))if(!component.has(next))pending.push(next);}for(const member of component)visited.add(member);
 const ens=[...component].filter(x=>enIds.has(x)).sort(),bgs=[...component].filter(x=>!enIds.has(x)).sort();
 const reasons=['Temporal compatibility only; semantic correspondence requires human review'];if(ens.length>1||bgs.length>1)reasons.push('Multiple cues are connected; no one-to-one mapping assumed');if([...english,...bg].some(c=>component.has(c.cue_id)&&c.boundary_clipped))reasons.push('Boundary-crossing cue text remains complete; in-clip coverage is uncertain');
 groups.push({english_cue_ids:ens,bulgarian_cue_ids:bgs,uncertain:true,uncertainty_reasons:reasons});}
 const enSpans=union(english.map(c=>[c.start,c.end])),bgSpans=union(bg.map(c=>[c.start,c.end]));let overlap=0;for(const [a,ae] of enSpans)for(const [b,be] of bgSpans)overlap+=Math.max(0,Math.min(ae,be)-Math.max(a,b));const sum=spans=>spans.reduce((value,[a,b])=>value+b-a,0),enSeconds=sum(enSpans),bgSeconds=sum(bgSpans);
 return {schema_version:1,kind:'reference_alignment',method:'Temporal overlap graph; no semantic equivalence claim',review_version:data.review_version,semantic_equivalence_verified:false,acoustic_speech_coverage_measured:false,edges,groups,unmatched_english_cue_ids:english.filter(c=>!neighbors.has(c.cue_id)).map(c=>c.cue_id),unmatched_bulgarian_cue_ids:bg.filter(c=>!neighbors.has(c.cue_id)).map(c=>c.cue_id),coverage:{temporal_overlap_seconds:overlap,english_cue_span_seconds:enSeconds,bulgarian_cue_span_seconds:bgSeconds,english_overlap_fraction:enSeconds?overlap/enSeconds:null,bulgarian_overlap_fraction:bgSeconds?overlap/bgSeconds:null,reason:'Subtitle cue spans, not measured acoustic speech coverage'}};
}
function showContext(cues,mapping){
 const box=document.getElementById('context');box.replaceChildren();const index=cues.findIndex(c=>c.cue_id===selectedId);
 if(index<0){box.append(el('p','Choose a Bulgarian cue to inspect its correspondence and neighboring dialogue.'));return;}
 const cue=cues[index],group=mapping.groups.find(g=>g.bulgarian_cue_ids.includes(cue.cue_id));
 box.append(el('strong','Bulgarian context — previous / selected / next'));
 for(let i=Math.max(0,index-1);i<=Math.min(cues.length-1,index+1);i++)box.append(el('p',(i===index?'Selected: ':'Neighbor: ')+seconds(cues[i].start)+'–'+seconds(cues[i].end)+' s · '+cues[i].text));
 let matched=group?english.map((c,i)=>group.english_cue_ids.includes(c.cue_id)?i:-1).filter(i=>i>=0):[];
 if(!matched.length){let nearest=0;english.forEach((en,i)=>{if(Math.abs((en.start+en.end)/2-(cue.start+cue.end)/2)<Math.abs((english[nearest].start+english[nearest].end)/2-(cue.start+cue.end)/2))nearest=i;});matched=[nearest];box.append(el('p','No positive-overlap correspondence. Nearest English below is context only; it is not a proposed translation match.'));}
 box.append(el('strong','English correspondence and neighboring dialogue — read-only'));
 const low=Math.max(0,Math.min(...matched)-1),high=Math.min(english.length-1,Math.max(...matched)+1);
 for(let i=low;i<=high;i++)box.append(el('p',(group?.english_cue_ids.includes(english[i].cue_id)?'Temporal candidate: ':'Neighbor: ')+english[i].cue_id+' · '+english[i].text));
}
function refresh(){
 const cues=draft(),invalid=cues.filter(c=>!valid(c));
 const mapping=correspondence(cues.filter(valid));
 for(const row of rows){row.article.classList.toggle('active',row.id===selectedId);const cue=cues.find(c=>c.cue_id===row.id),box=row.mapping;box.replaceChildren();if(!valid(cue)){box.append(el('p','Invalid timing. Use finite times inside this clip, with end after start.','invalid'));continue;}
 const group=mapping.groups.find(g=>g.bulgarian_cue_ids.includes(row.id));
 if(group){box.append(el('strong','Uncertain temporal correspondence: '+group.english_cue_ids.length+' English / '+group.bulgarian_cue_ids.length+' Bulgarian cues'));for(const id of group.english_cue_ids){const en=english.find(c=>c.cue_id===id);box.append(el('p',id+' · '+seconds(en.start)+'–'+seconds(en.end)+' s · '+en.text));}if(group.bulgarian_cue_ids.length>1)box.append(el('p','Connected Bulgarian cue IDs: '+group.bulgarian_cue_ids.join(', ')));for(const reason of group.uncertainty_reasons)box.append(el('p',reason));}
 else box.append(el('p','Unmatched: no positive English overlap. Listen and inspect neighboring context; no correspondence is forced.'));
 }
 document.getElementById('download').disabled=invalid.length>0;
 if(invalid.length)status.textContent=invalid.length+' cue(s) have invalid timing. Correct the highlighted timing before downloading.';
 showContext(cues,mapping);return {cues,mapping};
}
function addRow(cue,added=false){
 const id=added?'bg-new-'+(++nextCue):cue.cue_id,article=el('article',undefined,'cue');article.dataset.cueId=id;
 const head=el('div',undefined,'cue-meta');head.append(el('strong',id));
 const review=el('button','Review cue');review.type='button';const playButton=el('button','Play cue');playButton.type='button';const remove=el('button','Delete cue');remove.type='button';head.append(review,playButton,remove);article.append(head);
 const fields=el('div',undefined,'time-fields'),start=el('input'),end=el('input');for(const [name,input,value] of [['Start',start,cue.start],['End',end,cue.end]]){const label=el('label',name+' (seconds)');input.type='number';input.step='0.001';input.min='0';input.max=String(data.clip_duration_seconds);input.value=String(value);input.setAttribute('aria-label',id+' '+name.toLowerCase()+' seconds');label.append(input);fields.append(label);}article.append(fields);
 const label=el('label','Bulgarian text'),text=el('textarea');text.value=cue.text;text.lang='bg';text.setAttribute('aria-label',id+' Bulgarian text');label.append(text);article.append(label);
 const mapping=el('div',undefined,'mapping');article.append(mapping);
 if(cue.boundary_clipped)article.append(el('p','Boundary-crossing source cue: original full text is retained. Verify in-clip coverage rather than silently trimming.','small'));
 const row={id,article,start,end,text,mapping,original:added?null:cue};rows.push(row);bgList.append(article);
 function changed(){selectedId=id;status.textContent='Draft changed. Download separate corrections to preserve your edits.';refresh();}
 for(const input of [start,end,text]){input.addEventListener('input',changed);input.addEventListener('focus',()=>{selectedId=id;refresh();});}
 review.addEventListener('click',()=>{selectedId=id;refresh();});
 playButton.addEventListener('click',()=>{selectedId=id;const a=Number(start.value),b=Number(end.value);if(valid({start:a,end:b}))play(a,b);refresh();});
 remove.addEventListener('click',()=>{if(row.original?.source_cue_id)deleted.add(row.original.source_cue_id);rows.splice(rows.indexOf(row),1);article.remove();if(selectedId===id)selectedId=null;status.textContent='Cue deleted from this draft. Original reference is unchanged.';refresh();});
 return row;
}
for(const cue of data.bulgarian)addRow(cue);
document.getElementById('add-cue').addEventListener('click',()=>{const start=Math.max(0,Math.min(Number.isFinite(audio.currentTime)?audio.currentTime:0,data.clip_duration_seconds-.1));const row=addRow({start,end:Math.min(data.clip_duration_seconds,start+2),text:''},true);selectedId=row.id;status.textContent='New Bulgarian draft cue added. Enter its text and adjust timing, then download corrections.';refresh();row.text.focus();});
document.getElementById('download').addEventListener('click',()=>{
 try{const {cues,mapping}=refresh();if(cues.some(c=>!valid(c)))throw Error('Correct invalid cue times before downloading.');
 const segments=cues.map(({start,end,text})=>({start,end,text})),cue_edits=cues.map(c=>({source_cue_id:c.source_cue_id,review_id:c.cue_id,start:c.start,end:c.end,text:c.text}));
 const created_at=new Date().toISOString();
 const result={schema_version:1,kind:'reference_corrections',language:'bg',sample_id:data.sample_id,parent_reference_sha256:data.bulgarian_reference.sha256,segments,unintelligible_intervals:data.unintelligible_intervals,cue_edits,deleted_source_cue_ids:[...deleted],bilingual_review:{review_version:data.review_version,created_at,english_source:data.english_source,bulgarian_parent:data.bulgarian_reference,sample_manifest:data.sample_manifest,audio_sha256:data.audio.sha256,english_wording_dispute:data.english_wording_dispute,notes:document.getElementById('review-notes').value,correspondence:mapping,quality_promoted:false,semantic_correspondence_verified:false}};
 const url=URL.createObjectURL(new Blob([JSON.stringify(result,null,2)+'\n'],{type:'application/json'}));const link=document.createElement('a');link.href=url;link.download=data.sample_id+'.bg.corrections.'+created_at.replace(/[:.]/g,'-')+'.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);status.textContent='Downloaded separate Bulgarian corrections. Original English and Bulgarian references are unchanged. Keep each export as a new revision and declare review quality separately.';
 }catch(error){status.textContent='Corrections were not downloaded: '+error.message;}
});
refresh();
</script></html>"""
