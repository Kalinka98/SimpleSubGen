import html
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from benchmarks.artifacts import read_json, sha256_file, write_json
from benchmarks.reference_review import bind_reference, review_pack


class ReferenceReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.sample = self.root / "samples" / "scene"
        audio = self.sample / "inference/asr/audio.wav"
        audio.parent.mkdir(parents=True)
        audio.write_bytes(b"controlled local audio")
        self.audio_sha = sha256_file(audio)
        self.reference = self.sample / "references/english.json"
        write_json(
            self.reference,
            {
                "schema_version": 1,
                "kind": "reference",
                "language": "en",
                "quality_tier": "unverified_embedded",
                "segments": [
                    {"start": 0, "end": 1, "text": '</textarea><script>alert("hello")</script>'}
                ],
                "input_identity": {"audio_sha256": self.audio_sha},
            },
        )
        write_json(
            self.sample / "manifest.json",
            {
                "schema_version": 1,
                "kind": "dataset_sample",
                "status": "complete",
                "sample_id": "scene",
                "split": "development",
                "artifacts": {
                    "audio": {"path": "inference/asr/audio.wav", "sha256": self.audio_sha}
                },
            },
        )
        self.selection = self.root / "selection.json"
        write_json(
            self.selection,
            {
                "schema_version": 1,
                "kind": "asr_selection",
                "samples": [
                    {
                        "sample_id": "scene",
                        "sample_directory": str(self.sample),
                        "split": "development",
                        "reference_path": str(self.reference),
                        "reference_sha256": sha256_file(self.reference),
                    }
                ],
            },
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_local_sheet_escapes_reference_and_never_modifies_originals(self):
        original = {p: p.read_bytes() for p in self.sample.rglob("*") if p.is_file()}
        page = review_pack(self.sample, self.reference, self.root / "reviews/scene")
        text = page.read_text()
        self.assertNotIn("</textarea><script>alert", text)
        self.assertIn("&lt;script&gt;", text)
        self.assertIn("inference/asr/audio.wav", text)
        self.assertIn(sha256_file(self.reference), text)
        self.assertNotIn("https://", text)
        self.assertEqual(original, {p: p.read_bytes() for p in original})
        self.assertEqual(
            read_json(page.parent / "review.json")["reference_quality_tier"], "unverified_embedded"
        )
        with self.assertRaises(FileExistsError):
            review_pack(self.sample, self.reference, page.parent)

    def test_wrong_audio_and_source_adjacent_output_are_rejected(self):
        with self.assertRaises(ValueError):
            review_pack(self.sample, self.reference, self.sample / "review")
        document = read_json(self.reference)
        document["input_identity"]["audio_sha256"] = "different"
        write_json(self.reference, document)
        with self.assertRaisesRegex(ValueError, "identify"):
            review_pack(self.sample, self.reference, self.root / "reviews")

    def test_explicit_reference_binding_creates_selection_revision(self):
        before = self.selection.read_bytes()
        reviewed = self.root / "english.reviewed.v1.json"
        document = read_json(self.reference)
        document.update(quality_tier="human_reviewed_subtitle", reviews=[{"reviewer": "Human"}])
        write_json(reviewed, document)
        output = self.root / "selection.v2.json"
        bind_reference(self.selection, "scene", reviewed, output)
        row = read_json(output)["samples"][0]
        self.assertEqual(row["reference_sha256"], sha256_file(reviewed))
        self.assertEqual(row["reference_revision_sha256"], sha256_file(reviewed))
        self.assertEqual(row["reference_revision"], reviewed.name)
        self.assertEqual(row["reference_quality_tier"], "human_reviewed_subtitle")
        self.assertEqual(before, self.selection.read_bytes())
        self.assertEqual(read_json(output)["parent_selection_sha256"], sha256_file(self.selection))
        with self.assertRaises(FileExistsError):
            bind_reference(self.selection, "scene", reviewed, output)

    def test_holdout_is_not_entered_into_development_review(self):
        manifest = read_json(self.sample / "manifest.json")
        manifest["split"] = "holdout"
        write_json(self.sample / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "holdout"):
            review_pack(self.sample, self.reference, self.root / "reviews")

    @unittest.skipUnless(
        shutil.which("node"), "Node is required to exercise local review JavaScript"
    )
    def test_add_delete_and_download_create_separate_corrections(self):
        reference = read_json(self.reference)
        reference["segments"] = [
            {"start": 20, "end": 21, "text": "Delete this draft cue."},
            {"start": 5, "end": 6, "text": "Keep this original cue."},
        ]
        reference["cues"] = [
            {**reference["segments"][0], "cue_id": "c17"},
            {**reference["segments"][1], "cue_id": "c18"},
        ]
        write_json(self.reference, reference)
        original = {p: p.read_bytes() for p in self.sample.rglob("*") if p.is_file()}
        parent_sha = sha256_file(self.reference)
        page = review_pack(self.sample, self.reference, self.root / "reviews/editable")
        markup = page.read_text()
        rows = []
        for source_id, review_id, contents in re.findall(
            r'<tr data-source-cue-id="([^"]*)" data-review-id="([^"]*)">(.*?)</tr>',
            markup,
            re.DOTALL,
        ):
            rows.append(
                {
                    "sourceCueId": html.unescape(source_id),
                    "reviewId": html.unescape(review_id),
                    "start": re.search(r'class="start"[^>]*value="([^"]*)"', contents)[1],
                    "end": re.search(r'class="end"[^>]*value="([^"]*)"', contents)[1],
                    "text": html.unescape(re.search(r"<textarea>(.*?)</textarea>", contents)[1]),
                }
            )
        self.assertEqual([row["sourceCueId"] for row in rows], ["c17", "c18"])
        script = re.search(r"<script>(.*?)</script>", markup, re.DOTALL)[1]
        # Execute the generated script itself against the small DOM surface it
        # uses. No browser packages, network, media playback or file writes occur.
        harness = r"""
const vm=require('node:vm');
const input=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
const handlers={};const downloads=[];const revoked=[];let blob=null;
function element(id){return {textContent:'',value:'',addEventListener(type,fn){handlers[id+':'+type]=fn;}};}
const tbody=element('tbody');tbody.rows=[];
tbody.querySelectorAll=selector=>{if(selector!=='tr')throw Error(selector);return tbody.rows;};
tbody.appendChild=row=>tbody.rows.push(row);
function row(data={}){
 const fields={'.start':{value:data.start||''},'.end':{value:data.end||''},
  'textarea':{value:data.text||'',focus(){}}};
 return {dataset:{sourceCueId:data.sourceCueId,reviewId:data.reviewId},
  querySelector:selector=>fields[selector],
  remove(){tbody.rows.splice(tbody.rows.indexOf(this),1);}};
}
tbody.rows=input.rows.map(row);
const audio=element('audio');audio.currentTime=12.5;audio.duration=90;
audio.play=()=>Promise.resolve();audio.pause=()=>{};
const elements={audio,'add-cue':element('add-cue'),download:element('download'),
 excluded:element('excluded'),parent:element('parent'),status:element('status')};
elements.excluded.value='[[7,8]]';elements.parent.textContent=input.parent_sha;
const document={getElementById:id=>elements[id],querySelector:()=>tbody,
 createElement(tag){
  if(tag==='tr')return row();
  if(tag==='a')return {click(){downloads.push({filename:this.download,href:this.href,text:blob.parts.join(''),type:blob.options.type});}};
  throw Error(tag);
 }};
vm.runInNewContext(input.script,{document,console,Blob:class{constructor(parts,options){this.parts=parts;this.options=options;}},
 URL:{createObjectURL(value){blob=value;return 'blob:local-test';},revokeObjectURL(value){revoked.push(value);}},
 setTimeout(fn){fn();}});
handlers['add-cue:click']();
const added=tbody.rows.at(-1);
const initialAdded={start:added.querySelector('.start').value,end:added.querySelector('.end').value};
added.querySelector('.start').value='11.250';added.querySelector('.end').value='12.750';
added.querySelector('textarea').value="I'm, I'm here!";
function remove(target){handlers['tbody:click']({target:{closest(){return {dataset:{action:'delete'},closest(){return target;}};}}});}
remove(tbody.rows.find(item=>item.dataset.sourceCueId==='c17'));
handlers['add-cue:click']();remove(tbody.rows.at(-1));
handlers['download:click']();
added.querySelector('.end').value='10';handlers['download:click']();
console.log(JSON.stringify({initialAdded,downloads,revoked,status:elements.status.textContent}));
"""
        result = subprocess.run(
            [shutil.which("node"), "-e", harness],
            input=json.dumps({"script": script, "rows": rows, "parent_sha": parent_sha}),
            text=True,
            capture_output=True,
            check=True,
            timeout=10,
        )
        browser = json.loads(result.stdout)
        self.assertEqual(browser["initialAdded"], {"start": "12.500", "end": "14.500"})
        self.assertEqual(len(browser["downloads"]), 1)
        download = browser["downloads"][0]
        self.assertEqual(download["filename"], "english-reference-corrections.json")
        self.assertEqual(download["type"], "application/json")
        corrections = json.loads(download["text"])
        self.assertEqual(corrections["kind"], "reference_corrections")
        self.assertEqual(corrections["parent_reference_sha256"], parent_sha)
        self.assertEqual(corrections["deleted_source_cue_ids"], ["c17"])
        self.assertEqual(corrections["unintelligible_intervals"], [[7, 8]])
        self.assertEqual(
            corrections["segments"],
            [
                {"start": 5, "end": 6, "text": "Keep this original cue."},
                {"start": 11.25, "end": 12.75, "text": "I'm, I'm here!"},
            ],
        )
        self.assertEqual(corrections["cue_edits"][0]["source_cue_id"], "c18")
        self.assertIsNone(corrections["cue_edits"][1]["source_cue_id"])
        self.assertEqual(corrections["cue_edits"][1]["review_id"], "new-1")
        self.assertNotIn("quality_tier", corrections)
        self.assertEqual(browser["revoked"], ["blob:local-test"])
        self.assertIn("finite, increasing nonnegative times", browser["status"])
        self.assertEqual(original, {p: p.read_bytes() for p in original})
        self.assertEqual(
            read_json(page.parent / "review.json")["reference_quality_tier"], "unverified_embedded"
        )
