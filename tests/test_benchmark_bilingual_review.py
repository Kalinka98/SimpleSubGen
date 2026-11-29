"""CPU-only preparation and real-browser draft behavior, with synthetic inputs."""

import copy
import json
import re
import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

from benchmarks.artifacts import read_json, sha256_file, write_json
from benchmarks.bilingual_review import (
    INITIAL_SCENES,
    REVIEW_VERSION,
    create_bilingual_review,
    temporal_correspondence,
)
from benchmarks.dataset import review_reference


class BilingualReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.frozen = self.root / "frozen"
        self.inventory = self.frozen / "translation-preparation.json"
        self.selection = self.frozen / "selection.json"
        self.output = self.root / "review-output"
        self.scenes, self.rows = [], []
        for index, sample_id in enumerate(INITIAL_SCENES):
            sample_dir = self.root / "samples" / sample_id
            audio = sample_dir / "inference/asr/audio.wav"
            audio.parent.mkdir(parents=True)
            with wave.open(str(audio), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(8000)
                handle.writeframes(b"\0\0" * 80000)
            audio_sha = sha256_file(audio)
            en_path, bg_path = sample_dir / "references/en.json", sample_dir / "references/bg.json"
            tier = "verified_verbatim" if index == 0 else "human_reviewed_subtitle"
            en_segments = [
                {
                    "start": 0,
                    "end": 2,
                    "text": "No, no. </script><script>window.injected=true</script>",
                },
                {"start": 2, "end": 4, "text": "He ate fudge. __PAYLOAD__"},
                {"start": 5, "end": 7, "text": "A neighboring clause."},
            ]
            bg_segments = [
                {"start": 1, "end": 3, "text": "Не, не. <i>Оригинален текст.</i>"},
                {"start": 6, "end": 8, "text": "Съседен контекст."},
            ]
            for path, language, quality, segments in (
                (en_path, "en", tier, en_segments),
                (bg_path, "bg", "unverified_embedded", bg_segments),
            ):
                write_json(
                    path,
                    {
                        "schema_version": 1,
                        "kind": "reference",
                        "language": language,
                        "quality_tier": quality,
                        "input_identity": {"audio_sha256": audio_sha},
                        "clip_duration_seconds": 10,
                        "segments": segments,
                        "cues": [
                            {
                                **cue,
                                "cue_id": f"original-{language}-{i}",
                                "boundary_clipped": i == 0,
                            }
                            for i, cue in enumerate(segments)
                        ],
                    },
                )
            stream = {"index": 4, "codec_name": "subrip", "language": "bg"}
            write_json(
                sample_dir / "manifest.json",
                {
                    "schema_version": 1,
                    "kind": "dataset_sample",
                    "status": "complete",
                    "sample_id": sample_id,
                    "split": "development",
                    "selection": {"start_seconds": 100, "duration_seconds": 10},
                    "media": {
                        "path": str(self.root / "never-open-original-media.mkv"),
                        "sha256": "source-media-id",
                    },
                    "streams": {"audio": {"index": 1}, "bg": stream},
                    "artifacts": {
                        "audio": {"path": "inference/asr/audio.wav", "sha256": audio_sha},
                        "reference_bg": {
                            "path": "references/bg.json",
                            "sha256": sha256_file(bg_path),
                        },
                    },
                },
            )
            self.scenes.append(
                {
                    "sample_id": sample_id,
                    "split": "development",
                    "proposed_translation_scene": True,
                    "scope_confirmation_required": False,
                    "english_source": {
                        "path": str(en_path),
                        "sha256": sha256_file(en_path),
                        "quality_tier": tier,
                    },
                    "bulgarian_evaluation_reference": {
                        "path": str(bg_path),
                        "sha256": sha256_file(bg_path),
                        "quality_tier": "unverified_embedded",
                        "stream": stream,
                    },
                    "scope": {"verbatim_completeness_confirmed": index == 0},
                }
            )
            self.rows.append(
                {
                    "sample_id": sample_id,
                    "split": "development",
                    "sample_directory": str(sample_dir),
                    "reference_path": str(en_path),
                    "reference_sha256": sha256_file(en_path),
                }
            )
        # Metadata reservations need not be opened, prepared or rendered.
        self.rows.append(
            {
                "sample_id": "reserved-holdout",
                "split": "holdout",
                "sample_directory": "/does-not-exist/holdout",
            }
        )
        self._pin()

    def _pin(self):
        write_json(
            self.inventory,
            {
                "schema_version": 1,
                "kind": "translation_evaluation_preparation",
                "scenes": self.scenes,
            },
        )
        write_json(
            self.selection, {"schema_version": 1, "kind": "asr_selection", "samples": self.rows}
        )
        write_json(
            self.frozen / "report.json",
            {
                "schema_version": 1,
                "kind": "reviewed_reference_registration",
                "status": "complete",
                "translation_preparation": {
                    "path": str(self.inventory),
                    "sha256": sha256_file(self.inventory),
                },
                "selection": {"path": str(self.selection), "sha256": sha256_file(self.selection)},
                "preserved_groundhog_day_02_dispute": {
                    "wording": "'ate fudge' versus 'hate fudge'",
                    "documentation": "docs/overlap-reconciliation.md",
                    "status": "Unchanged",
                },
            },
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_preparation_is_exact_five_readonly_sources_and_unique_outputs(self):
        before = {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        output = create_bilingual_review(self.inventory, self.selection, self.output)
        report = read_json(output / "report.json")
        self.assertEqual(report["scene_ids"], list(INITIAL_SCENES))
        self.assertEqual(report["status"], "complete")
        self.assertFalse(report["quality_promoted"])
        self.assertFalse(report["inference_performed"])
        self.assertEqual(report["sources"]["inventory"]["sha256"], sha256_file(self.inventory))
        self.assertEqual(before, {path: path.read_bytes() for path in before})
        second = create_bilingual_review(self.inventory, self.selection, self.output)
        self.assertNotEqual(output, second)
        self.assertEqual(5, len(report["scenes"]))
        for row in report["scenes"]:
            scene = read_json(output / row["review"]["path"])
            self.assertEqual(scene["review_version"], REVIEW_VERSION)
            self.assertEqual(scene["bulgarian"][0]["source_cue_id"], "original-bg-0")
            self.assertTrue(scene["correspondence"]["groups"][0]["uncertain"])
            self.assertEqual(sha256_file(output / row["page"]), row["page_sha256"])
        self.assertNotIn("holdout", (output / "index.html").read_text())

    def test_mismatched_inventory_hash_or_selection_binding_is_rejected(self):
        original = self.inventory.read_bytes()
        self.inventory.write_text(original.decode() + " ")
        with self.assertRaisesRegex(ValueError, "Inventory SHA256"):
            create_bilingual_review(self.inventory, self.selection, self.output)
        self.inventory.write_bytes(original)
        other = self.root / "other-selection.json"
        shutil.copyfile(self.selection, other)
        with self.assertRaisesRegex(ValueError, "path differs"):
            create_bilingual_review(self.inventory, other, self.output)
        self.assertFalse(self.output.exists())

    def test_bad_reference_audio_or_stream_identity_is_rejected(self):
        bg_path = Path(self.scenes[0]["bulgarian_evaluation_reference"]["path"])
        original = bg_path.read_bytes()
        ref = read_json(bg_path)
        ref["input_identity"]["audio_sha256"] = "wrong-audio"
        write_json(bg_path, ref)
        self.scenes[0]["bulgarian_evaluation_reference"]["sha256"] = sha256_file(bg_path)
        self._pin()
        with self.assertRaisesRegex(ValueError, "audio identities"):
            create_bilingual_review(self.inventory, self.selection, self.output)
        bg_path.write_bytes(original)
        self.scenes[0]["bulgarian_evaluation_reference"]["sha256"] = sha256_file(bg_path)
        self.scenes[0]["bulgarian_evaluation_reference"]["stream"] = {"index": 99}
        self._pin()
        with self.assertRaisesRegex(ValueError, "stream identity"):
            create_bilingual_review(self.inventory, self.selection, self.output)

    def test_holdout_missing_scene_and_output_in_source_are_rejected(self):
        self.rows[0]["split"] = "holdout"
        self._pin()
        with self.assertRaisesRegex(ValueError, "holdout"):
            create_bilingual_review(self.inventory, self.selection, self.output)
        self.rows[0]["split"] = "development"
        self.scenes.pop()
        self._pin()
        with self.assertRaisesRegex(ValueError, "exactly one"):
            create_bilingual_review(self.inventory, self.selection, self.output)
        self.scenes.append(copy.deepcopy(self.scenes[-1]))
        self.scenes[-1]["sample_id"] = INITIAL_SCENES[-1]
        self._pin()
        with self.assertRaisesRegex(ValueError, "outside"):
            create_bilingual_review(
                self.inventory, self.selection, Path(self.rows[0]["sample_directory"]) / "review"
            )

    def test_escaped_source_text_and_unchanged_groundhog_dispute(self):
        output = create_bilingual_review(self.inventory, self.selection, self.output)
        page = (output / "groundhog-day-02/index.html").read_text()
        self.assertNotIn("</script><script>window.injected", page)
        self.assertIn(r"\u003c/script\u003e", page)
        payload = json.loads(
            re.search(
                r'<script id="review-data" type="application/json">(.*?)</script>', page, re.DOTALL
            )[1]
        )
        self.assertEqual(payload["english"][1]["text"], "He ate fudge. __PAYLOAD__")
        self.assertIn("hate fudge", payload["english_wording_dispute"]["wording"])
        self.assertEqual(
            payload["english_source"]["sha256"], self.scenes[0]["english_source"]["sha256"]
        )
        self.assertNotIn("fetch(", page)
        self.assertNotIn("XMLHttpRequest", page)
        self.assertNotIn("https://", page)

    def test_many_to_many_overlap_unmatched_and_boundary_evidence(self):
        en = [
            {"cue_id": "en-a", "start": 0, "end": 2, "text": "No, no."},
            {"cue_id": "en-b", "start": 2, "end": 4, "text": "Again."},
            {"cue_id": "en-gap", "start": 8, "end": 9, "text": "Unmatched."},
        ]
        bg = [
            {"cue_id": "bg-a", "start": 1, "end": 3, "text": "Не, не.", "boundary_clipped": True},
            {"cue_id": "bg-b", "start": 2.5, "end": 5, "text": "Пак."},
            {"cue_id": "bg-gap", "start": 6, "end": 7, "text": "Няма съответствие."},
        ]
        before = copy.deepcopy((en, bg))
        mapping = temporal_correspondence(en, bg)
        self.assertEqual(mapping["groups"][0]["english_cue_ids"], ["en-a", "en-b"])
        self.assertEqual(mapping["groups"][0]["bulgarian_cue_ids"], ["bg-a", "bg-b"])
        self.assertTrue(mapping["groups"][0]["uncertain"])
        self.assertIn("Boundary-crossing", " ".join(mapping["groups"][0]["uncertainty_reasons"]))
        self.assertEqual(mapping["unmatched_english_cue_ids"], ["en-gap"])
        self.assertEqual(mapping["unmatched_bulgarian_cue_ids"], ["bg-gap"])
        self.assertFalse(mapping["semantic_equivalence_verified"])
        self.assertFalse(mapping["acoustic_speech_coverage_measured"])
        self.assertEqual((en, bg), before)
        bg[0]["start"], bg[0]["end"] = 9, 10
        changed = temporal_correspondence(en, bg)
        self.assertNotEqual(mapping["groups"], changed["groups"])

    def test_correspondence_rejects_bad_times_and_duplicate_ids(self):
        cue = {"cue_id": "en-a", "start": 1, "end": 1, "text": "Same."}
        with self.assertRaisesRegex(ValueError, "increasing"):
            temporal_correspondence([cue], [])
        cue["end"] = 2
        with self.assertRaisesRegex(ValueError, "unique"):
            temporal_correspondence([cue, copy.deepcopy(cue)], [])

    @unittest.skipUnless(
        shutil.which("node"), "Node is optional for executing the local editor JavaScript"
    )
    def test_editor_edit_add_delete_seek_and_download_compatible_corrections(self):
        output = create_bilingual_review(self.inventory, self.selection, self.output)
        page = output / "groundhog-day-02/index.html"
        harness = r"""<script>
(async()=>{try{
 const initial=correspondence(draft());
 const readonly=document.querySelectorAll('#english-cues input,#english-cues textarea').length===0;
 const first=rows[0];first.start.value='.5';first.end.value='7';first.text.value='Не, не. Име, име!';
 first.text.dispatchEvent(new Event('input'));
 const changed=correspondence(draft());
 const context=document.getElementById('context').textContent;
 const selectedContext=context.includes('English correspondence')&&context.includes('Selected:');
 [...first.article.querySelectorAll('button')].find(b=>b.textContent==='Play cue').click();const seeked=audio.currentTime===.25;
 first.start.value='';first.start.dispatchEvent(new Event('input'));const rejectsBlank=document.getElementById('download').disabled;
 first.start.value='.5';first.start.dispatchEvent(new Event('input'));
 audio.currentTime=7.5;document.getElementById('add-cue').click();
 const added=rows.at(-1);added.text.value='Добавена реплика.';added.text.dispatchEvent(new Event('input'));
 const second=rows[1];[...second.article.querySelectorAll('button')].find(b=>b.textContent==='Delete cue').click();
 let blob=null;URL.createObjectURL=value=>{blob=value;return 'blob:local-review-test';};URL.revokeObjectURL=()=>{};
 let filename='';HTMLAnchorElement.prototype.click=function(){filename=this.download;};
 document.getElementById('download').click();if(!blob)throw Error(document.getElementById('status').textContent);
 const correction=JSON.parse(await blob.text());
 const result={initial,changed,readonly,selectedContext,seeked,rejectsBlank,filename,correction,context,injected:Boolean(window.injected),
 englishCueCount:document.querySelectorAll('#english-cues .cue').length,remainingBulgarian:rows.length,invalidBlocked:document.getElementById('download').disabled,
 width:innerWidth,overflow:document.documentElement.scrollWidth>innerWidth};
 const pre=document.createElement('pre');pre.id='bilingual-test-results';pre.textContent=JSON.stringify(result);document.body.append(pre);
}catch(error){const pre=document.createElement('pre');pre.id='bilingual-test-results';pre.textContent=JSON.stringify({error:error.stack});document.body.append(pre);}})();
</script>"""
        script = re.search(r"<script>\n(.*?)</script>", page.read_text(), re.DOTALL)[1]
        metadata = read_json(page.parent / "review.json")
        dom_harness = r"""
const vm=require('node:vm');const input=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
class Element{
 constructor(tag='div'){this.tagName=tag;this.children=[];this.dataset={};this.handlers={};this.value='';this._text='';this.disabled=false;this.className='';this.classList={toggle:(name,on)=>{const values=new Set(this.className.split(' ').filter(Boolean));if(on)values.add(name);else values.delete(name);this.className=[...values].join(' ');}};}
 append(...nodes){for(const node of nodes){node.parentNode=this;this.children.push(node);}}
 replaceChildren(...nodes){this.children=[];this._text='';this.append(...nodes);}
 set textContent(value){this.children=[];this._text=value;}
 get textContent(){return this._text+this.children.map(c=>c.textContent).join('');}
 setAttribute(name,value){this[name]=value;}
 addEventListener(name,fn){(this.handlers[name]??=[]).push(fn);}
 dispatchEvent(event){for(const fn of this.handlers[event.type]??[])fn(event);}
 click(){this.dispatchEvent({type:'click'});}
 focus(){this.dispatchEvent({type:'focus'});}
 remove(){this.parentNode.children.splice(this.parentNode.children.indexOf(this),1);}
 querySelectorAll(selector){let nodes=[];for(const child of this.children)nodes.push(child,...child.querySelectorAll(selector));return nodes.filter(n=>selector.startsWith('.')?n.className.split(' ').includes(selector.slice(1)):n.tagName===selector);}
}
class Anchor extends Element{constructor(){super('a');}click(){}}
const ids={};for(const id of ['review-data','audio','bulgarian-cues','status','sample-id','english-tier','bulgarian-tier','identities','dispute','english-cues','context','download','add-cue','review-notes'])ids[id]=new Element();
ids['review-data'].textContent=JSON.stringify(input.metadata);
ids.audio.currentTime=0;ids.audio.duration=input.metadata.clip_duration_seconds;ids.audio.play=()=>Promise.resolve();ids.audio.pause=()=>{};
const body=new Element('body');for(const node of Object.values(ids))body.append(node);
const document={body,documentElement:{scrollWidth:1200},getElementById(id){return ids[id]??body.children.find(x=>x.id===id);},createElement:tag=>tag==='a'?new Anchor():new Element(tag),querySelectorAll(selector){return selector.split(',').flatMap(part=>{const [parent,child]=part.split(' ');return ids[parent.slice(1)].querySelectorAll(child);});}};
const sandbox={document,Blob,URL:{createObjectURL(){return 'blob:local';},revokeObjectURL(){}},HTMLAnchorElement:Anchor,Event:class{constructor(type){this.type=type;}},setTimeout(){},console,innerWidth:1200};sandbox.window=sandbox;
const context=vm.createContext(sandbox);
(async()=>{vm.runInContext(input.script,context);await vm.runInContext(input.actions,context);const result=document.getElementById('bilingual-test-results');if(!result)throw Error('Missing editor result');process.stdout.write(result.textContent);})().catch(error=>{console.error(error);process.exitCode=1;});
"""
        completed = subprocess.run(
            [shutil.which("node"), "-e", dom_harness],
            input=json.dumps(
                {
                    "metadata": metadata,
                    "script": script,
                    "actions": harness.removeprefix("<script>").removesuffix("</script>"),
                }
            ),
            check=True,
            capture_output=True,
            text=True,
            timeout=20,
        )
        result = json.loads(completed.stdout)
        self.assertNotIn("error", result)
        self.assertTrue(result["readonly"])
        self.assertTrue(result["selectedContext"])
        self.assertTrue(result["seeked"])
        self.assertTrue(result["rejectsBlank"])
        self.assertFalse(result["injected"])
        self.assertFalse(result["overflow"])
        self.assertFalse(result["invalidBlocked"])
        self.assertEqual(result["remainingBulgarian"], 2)
        original = read_json(page.parent / "review.json")
        for key in (
            "edges",
            "groups",
            "coverage",
            "unmatched_english_cue_ids",
            "unmatched_bulgarian_cue_ids",
        ):
            self.assertEqual(result["initial"][key], original["correspondence"][key])
        self.assertNotEqual(result["initial"]["groups"], result["changed"]["groups"])
        self.assertEqual(len(result["changed"]["groups"][0]["english_cue_ids"]), 3)
        correction = result["correction"]
        self.assertEqual(correction["kind"], "reference_corrections")
        self.assertEqual(
            correction["parent_reference_sha256"], original["bulgarian_reference"]["sha256"]
        )
        self.assertEqual(correction["deleted_source_cue_ids"], ["original-bg-1"])
        self.assertEqual(correction["segments"][0]["text"], "Не, не. Име, име!")
        self.assertEqual(correction["segments"][1]["text"], "Добавена реплика.")
        self.assertEqual(correction["cue_edits"][1]["source_cue_id"], None)
        self.assertIn("groundhog-day-02.bg.corrections.", result["filename"])
        self.assertFalse(correction["bilingual_review"]["quality_promoted"])
        self.assertIn(
            "hate fudge", correction["bilingual_review"]["english_wording_dispute"]["wording"]
        )
        corrected = self.root / "corrections.downloaded.json"
        write_json(corrected, correction)
        reviewed = self.root / "bg.human.v1.json"
        review_reference(
            Path(original["bulgarian_reference"]["path"]),
            reviewed,
            "human_reviewed_subtitle",
            "Synthetic reviewer",
            "Test export compatibility, not actual reference review",
            corrected,
        )
        self.assertEqual(read_json(reviewed)["segments"], correction["segments"])


if __name__ == "__main__":
    unittest.main()
