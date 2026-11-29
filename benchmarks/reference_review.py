"""Local listening sheets and explicit reference-revision bindings; no inference."""

from __future__ import annotations

import copy
import html
import json
import os
import re
from pathlib import Path
from urllib.parse import quote

from .artifacts import (
    artifact_path,
    read_json,
    sha256_file,
    utc_now,
    validate_segments,
    write_json,
    write_text,
)


def _new(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Choose a new artifact path: {path}")


def review_pack(sample_dir: Path, reference_path: Path, output_dir: Path) -> Path:
    sample_dir, reference_path = sample_dir.resolve(), reference_path.resolve()
    manifest, reference = read_json(sample_dir / "manifest.json"), read_json(reference_path)
    if manifest.get("kind") != "dataset_sample" or manifest.get("status") != "complete":
        raise ValueError("Review needs a complete prepared dataset sample")
    if manifest.get("split") != "development":
        raise ValueError("This development review workflow leaves holdout samples reserved")
    audio = manifest["artifacts"]["audio"]
    if reference.get("kind") != "reference" or reference.get("language") != "en":
        raise ValueError("ASR review needs an English reference")
    if (reference.get("input_identity") or {}).get("audio_sha256") != audio["sha256"]:
        raise ValueError("Reference does not identify the selected sample audio")
    segments = validate_segments(reference.get("segments"))
    output_dir = output_dir.resolve()
    if output_dir.is_relative_to(sample_dir):
        raise ValueError("Keep listening sheets outside sample/reference/inference directories")
    _new(output_dir)
    audio_path = artifact_path(sample_dir, audio["path"])
    if sha256_file(audio_path) != audio["sha256"]:
        raise ValueError("Selected sample audio changed")
    digest = sha256_file(reference_path)
    output_dir.mkdir(parents=True)
    audio_url = quote(os.path.relpath(audio_path, output_dir), safe="/")
    escape = html.escape
    rows = []
    for index, segment in enumerate(segments):
        source_cues = reference.get("cues") or []
        source = source_cues[index] if index < len(source_cues) else {}
        cue_id = source.get("cue_id", f"segment-{index}")
        rows.append(
            f'<tr data-source-cue-id="{escape(str(cue_id), quote=True)}" data-review-id="original-{index}">'
            '<td><button type="button" data-action="play">Play cue</button>'
            '<button type="button" data-action="delete">Delete cue</button></td>'
            f'<td><label>Start <input class="start" type="number" step="0.001" value="{segment["start"]}"></label>'
            f'<label>End <input class="end" type="number" step="0.001" value="{segment["end"]}"></label></td>'
            f"<td><label>Cue {index + 1}<textarea>{escape(segment['text'])}</textarea></label></td></tr>"
        )
    metadata = {
        "schema_version": 1,
        "kind": "reference_review_pack",
        "review_format_version": 2,
        "created_at": utc_now(),
        "sample_id": manifest["sample_id"],
        "sample_manifest_sha256": sha256_file(sample_dir / "manifest.json"),
        "reference_path": str(reference_path),
        "reference_sha256": digest,
        "audio_sha256": audio["sha256"],
        "reference_quality_tier": reference.get("quality_tier"),
        "note": "Listening/editing does not promote a reference; record review in a new reference version",
    }
    # Data is in escaped HTML fields, never interpolated into executable JavaScript.
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Local ASR reference review</title>
<style>body{font:16px system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem}audio{width:100%;position:sticky;top:0;background:white}table{width:100%}td{vertical-align:top;padding:.4rem}textarea{display:block;width:100%;min-height:4rem}td:last-child{width:65%}input{display:block;width:8rem}button{padding:.6rem}label{display:block}#status{white-space:pre-wrap}</style>
<h1>Local ASR reference review</h1>
<p>Sample: <strong>SAMPLE</strong>. Reference quality: <strong>TIER</strong>.</p>
<p>Listen to every spoken word. Preserve repetitions and false starts; mark genuinely unintelligible intervals. Subtitle density and embedded text do not prove what was spoken.</p>
<audio id="audio" controls preload="metadata" src="AUDIO"></audio>
<table><caption>Clip-relative seconds and editable reference text</caption><tbody>ROWS</tbody></table>
<button id="add-cue" type="button">Add cue at playhead</button>
<label>Unintelligible intervals, JSON array of [start,end] pairs<textarea id="excluded">EXCLUDED</textarea></label>
<button id="download" type="button">Download separate corrections JSON</button>
<p id="status" role="status">Corrections stay in this page until downloaded. Review quality must be recorded separately with dataset-review.</p>
<p>Frozen parent reference SHA256: <code id="parent">DIGEST</code></p>
<script>
const audio=document.getElementById('audio');let stopAt=null;
const tbody=document.querySelector('tbody');const deleted=new Set();let nextCue=0;
tbody.addEventListener('click',event=>{
 const button=event.target.closest('button[data-action]');if(!button)return;
 const row=button.closest('tr');
 if(button.dataset.action==='delete'){
  if(row.dataset.sourceCueId)deleted.add(row.dataset.sourceCueId);
  row.remove();document.getElementById('status').textContent='Cue removed from this draft; original reference is unchanged.';return;
 }
 audio.currentTime=Math.max(0,Number(row.querySelector('.start').value)-.25);
 stopAt=Number(row.querySelector('.end').value)+.25;audio.play().catch(e=>document.getElementById('status').textContent=e.message);
});
document.getElementById('add-cue').addEventListener('click',()=>{
 const row=document.createElement('tr');row.dataset.reviewId='new-'+(++nextCue);
 row.innerHTML='<td><button type="button" data-action="play">Play cue</button><button type="button" data-action="delete">Delete cue</button></td><td><label>Start <input class="start" type="number" step="0.001"></label><label>End <input class="end" type="number" step="0.001"></label></td><td><label>New cue<textarea></textarea></label></td>';
 const duration=Number.isFinite(audio.duration)&&audio.duration>0?audio.duration:Infinity;
 const start=Math.max(0,Math.min(audio.currentTime,duration-.1));
 row.querySelector('.start').value=start.toFixed(3);
 row.querySelector('.end').value=Math.min(duration,start+2).toFixed(3);
 tbody.appendChild(row);row.querySelector('textarea').focus();
});
audio.addEventListener('timeupdate',()=>{if(stopAt!==null&&audio.currentTime>=stopAt){audio.pause();stopAt=null;}});
document.getElementById('download').addEventListener('click',()=>{
 try{
  const rows=[...tbody.querySelectorAll('tr')].sort((a,b)=>Number(a.querySelector('.start').value)-Number(b.querySelector('.start').value));
  const segments=rows.map(row=>({start:Number(row.querySelector('.start').value),end:Number(row.querySelector('.end').value),text:row.querySelector('textarea').value}));
  if(segments.some(s=>!Number.isFinite(s.start)||!Number.isFinite(s.end)||s.start<0||s.end<=s.start))throw Error('Every cue needs finite, increasing nonnegative times.');
  const unintelligible_intervals=JSON.parse(document.getElementById('excluded').value);
  if(!Array.isArray(unintelligible_intervals)||unintelligible_intervals.some(p=>!Array.isArray(p)||p.length!==2||!p.every(Number.isFinite)||p[0]<0||p[1]<=p[0]))throw Error('Invalid unintelligible intervals.');
  const cue_edits=rows.map((row,index)=>({source_cue_id:row.dataset.sourceCueId||null,review_id:row.dataset.reviewId,...segments[index]}));
  const result={schema_version:1,kind:'reference_corrections',parent_reference_sha256:document.getElementById('parent').textContent,segments,unintelligible_intervals,cue_edits,deleted_source_cue_ids:[...deleted]};
  const url=URL.createObjectURL(new Blob([JSON.stringify(result,null,2)+'\\n'],{type:'application/json'}));
  const link=document.createElement('a');link.href=url;link.download='english-reference-corrections.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  document.getElementById('status').textContent='Downloaded corrections. Original references remain unchanged. Record human review in a new reference version.';
 }catch(error){document.getElementById('status').textContent=error.message;}
});
</script></html>"""
    # One replacement pass keeps tokens inside user text from being expanded again.
    replacements = {
        "SAMPLE": escape(manifest["sample_id"]),
        "TIER": escape(str(reference.get("quality_tier"))),
        "AUDIO": escape(audio_url, quote=True),
        "ROWS": "".join(rows),
        "EXCLUDED": escape(json.dumps(reference.get("unintelligible_intervals", []))),
        "DIGEST": digest,
    }
    page = re.sub("|".join(replacements), lambda match: replacements[match[0]], page)
    write_text(output_dir / "index.html", page)
    write_json(output_dir / "review.json", metadata)
    return output_dir / "index.html"


def bind_reference(
    selection_path: Path, sample_id: str, reference_path: Path, output: Path
) -> None:
    """Create a new selection revision; successful inference remains independently reusable."""
    _new(output)
    selection, reference = read_json(selection_path), read_json(reference_path)
    if selection.get("kind") != "asr_selection":
        raise ValueError("Expected an ASR selection sheet")
    result = copy.deepcopy(selection)
    matches = [s for s in result.get("samples", []) if s.get("sample_id") == sample_id]
    if len(matches) != 1 or matches[0].get("split") != "development":
        raise ValueError("Select exactly one development sample; holdout remains reserved")
    sample = read_json(Path(matches[0]["sample_directory"]) / "manifest.json")
    if reference.get("kind") != "reference" or reference.get("language") != "en":
        raise ValueError("Select an explicit English reference revision")
    if (reference.get("input_identity") or {}).get("audio_sha256") != sample["artifacts"]["audio"][
        "sha256"
    ]:
        raise ValueError("New reference has a different audio identity")
    tier = reference.get("quality_tier")
    if tier not in {"unverified_embedded", "human_reviewed_subtitle", "verified_verbatim"}:
        raise ValueError("Reference needs an explicit quality tier")
    reference_digest = sha256_file(reference_path)
    matches[0].update(
        reference_path=str(reference_path.resolve()),
        reference_sha256=reference_digest,
        reference_revision_sha256=reference_digest,
        reference_revision=reference.get("revision", reference_path.name),
        reference_quality_tier=tier,
    )
    result.update(parent_selection_sha256=sha256_file(selection_path), revised_at=utc_now())
    write_json(output, result)


def add_commands(commands) -> None:
    review = commands.add_parser("asr-review", help="Create a local listening/correction sheet")
    review.add_argument("--sample", required=True, type=Path)
    review.add_argument("--reference", required=True, type=Path)
    review.add_argument("--output", required=True, type=Path)
    binding = commands.add_parser(
        "asr-reference-bind", help="Create a selection revision with an explicit reference"
    )
    binding.add_argument("--selection", required=True, type=Path)
    binding.add_argument("--sample-id", required=True)
    binding.add_argument("--reference", required=True, type=Path)
    binding.add_argument("--output", required=True, type=Path)


def dispatch(args) -> int:
    if args.command == "asr-review":
        print(f"Open locally: {review_pack(args.sample, args.reference, args.output)}")
    else:
        bind_reference(args.selection, args.sample_id, args.reference, args.output)
        print(f"New selection revision: {args.output.resolve()}")
    return 0
