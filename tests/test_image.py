"""Offline regression tests. All classifier outputs here are synthetic."""
import io
import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.update(USE_TF="0", HF_HUB_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1")
from PIL import Image
from models.image.scoring import combine, verdict, fake_index, score
from scripts.image_data import load, prepare, save
from scripts.eval import evaluate, metrics, report, tune


class Scores(unittest.TestCase):
    def test_label_order(self):
        self.assertEqual(fake_index({"1":"FAKE","0":"real"}),1)
        self.assertEqual(fake_index({0:"Deepfake",1:"Real"}),0)
        for mapping in [{0:"LABEL_0",1:"LABEL_1"}, {0:"real",1:"real"}, {}, None]:
            with self.assertRaises(ValueError):
                fake_index(mapping)

    def test_scores(self):
        for value in [float("nan"),float("inf"),-1,1.01,True,None]:
            with self.assertRaises(ValueError):
                score(value)
        self.assertEqual([verdict(v) for v in (.42,.42001,.67999,.68)],["real","uncertain","uncertain","fake"])
        self.assertEqual(combine(.73,.98,True),.73)
        self.assertEqual(combine(.73,.98,False),.98)
        self.assertAlmostEqual(combine(.2,.6,False),.46)
        self.assertAlmostEqual(combine(.2,.6,True),.36)

    def test_uncertainty_and_calibration(self):
        rows = [dict(label=y,fake_score=p) for y,p in
                [("real",.1),("real",.9),("fake",.5),("fake",.9)]]
        m = metrics(rows)
        self.assertEqual(m["coverage"],.75)
        self.assertEqual(m["recall_fake"],.5)
        self.assertEqual(m["fnr"],0)
        self.assertEqual(m["fpr"],.5)
        self.assertEqual(m["accuracy_all"],.5)
        self.assertAlmostEqual(m["accuracy_decided"],2/3)
        self.assertAlmostEqual(m["brier"],.27)
        self.assertAlmostEqual(m["ece10"],.35)
        abstained = metrics([rows[2]])
        for key in ("accuracy_decided","precision_fake","fpr"):
            self.assertIsNone(abstained[key])

    def test_groups(self):
        row = dict(dataset="a", kind="photo", label="real", fake_score=.3, vit=.2, siglip=.4)
        self.assertFalse(report([row],(.4,.6))["groups"])
        rows = [dict(row, group=g,annotation_source="review",verified_annotation=True)
                for g in ("A","B")]
        self.assertEqual(len(report(rows,(.4,.6))["groups"]),2)


class Dataset(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.records = []
        rng = random.Random(10)
        for i in range(26):
            name = f"{i}.png"
            Image.frombytes("RGB",(32,32),rng.randbytes(3072)).save(self.root/name)
            self.records.append(dict(path=name,dataset="base" if i<24 else "holdout",
                label="fake" if i%2 else "real",version="1",license="fixture",source=str(i),
                kind="fixture",label_source="test only"))

    def build(self):
        return prepare(self.root,self.records,external=["holdout"])

    def test_transitive_and_external(self):
        self.records[0]["identity_ids"] = ["person"]
        self.records[1].update(identity_ids=["person"],source_ids=["original"])
        self.records[2]["source_ids"] = ["original"]
        self.records[3]["source"] = "24"
        (self.root/"4.png").write_bytes((self.root/"0.png").read_bytes())
        data = self.build()
        self.records.reverse()
        self.assertEqual(self.build(),data)
        by_path = {r["path"]:r for r in data["rows"]}
        self.assertEqual(len({by_path[f"{i}.png"]["component"] for i in (0,1,2,4)}),1)
        self.assertEqual(by_path["3.png"]["split"],"quarantine")
        self.assertEqual(by_path["24.png"]["split"],"external")
        self.assertEqual({r["split"] for r in data["rows"]},{"train","validation","test","external","quarantine"})

    def test_near_duplicate(self):
        with Image.open(self.root/"0.png") as im:
            im.putpixel((0,0),(120,120,120))
            im.save(self.root/"2.png")
        rows = [r for r in self.build()["rows"] if r["path"] in ("0.png","2.png")]
        self.assertEqual(rows[0]["component"],rows[1]["component"])

    def test_invalid_metadata(self):
        for key,value in [("group","assumed"),("license",""),("label",1),("source_ids","bad"),
                          ("expected_sha256","wrong"),("path","../outside.png")]:
            with self.assertRaises(ValueError):
                prepare(self.root,[dict(self.records[0], **{key:value})]+self.records[1:])
        (self.root/"1.png").write_bytes((self.root/"0.png").read_bytes())
        with self.assertRaisesRegex(ValueError,"Conflicting"):
            self.build()

    def test_tamper(self):
        data = self.build()
        path = self.root/"manifest.json"
        save(path,data)
        self.assertEqual(load(path),data)
        data["rows"][0]["split"]="changed"
        path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            load(path)

    def test_legacy_comparison(self):
        def predict(raw):
            return dict(label="real", face_detected=True, ensemble_breakdown=dict(
                final_fake_score=.1,vit_fake_prob=.1,siglip_fake_prob=.1))
        models = {"labels":[{"0":"Real","1":"Fake"},{"0":"Fake","1":"Real"}]}
        run = evaluate(self.build(),self.root,predict,models)
        self.assertEqual(run["predictions"][0]["legacy_index_zero"],.9)
        self.assertIn("legacy_index_zero",run["reports"]["validation"]["overall"])

    def test_independent_phases(self):
        data = self.build()
        seen = []
        def predict(raw):
            seen.append(raw)
            return dict(label="uncertain", face_detected=False, ensemble_breakdown=dict(
                final_fake_score=.5,vit_fake_prob=.5,siglip_fake_prob=.5))
        validation = evaluate(data,self.root,predict,"fixture")
        self.assertEqual(seen,[(self.root/r["path"]).read_bytes() for r in data["rows"] if r["split"]=="validation"])
        seen.clear()
        test = evaluate(data,self.root,predict,"fixture",validation)
        self.assertEqual(set(test["reports"]),{"test","external"})
        self.assertEqual(test["reports"]["external"]["overall"]["baseline"]["n"],2)
        self.assertEqual(seen,[(self.root/r["path"]).read_bytes() for r in data["rows"] if r["split"] in ("test","external")])
        with self.assertRaises(ValueError):
            tune(test["predictions"])
        with self.assertRaises(ValueError):
            evaluate(data,self.root,predict,"changed",validation)
        validation["limits"]=[0,1]
        with self.assertRaises(ValueError):
            evaluate(data,self.root,predict,"fixture",validation)


class Pipeline(unittest.TestCase):
    def test_logits(self):
        import torch
        from models.image.scoring import fake_probability
        logits = torch.tensor([[0.,1.]])
        self.assertAlmostEqual(fake_probability(logits,{0:"Real",1:"Fake"}),.7310586)
        with self.assertRaises(ValueError):
            fake_probability(logits[:,:1],{0:"Real",1:"Fake"})

    def test_checkpoint_orders(self):
        import torch
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from models.image import vit_detector, siglip_detector
        for module, name, labels, expected in [
            (vit_detector, "vit", {0:"Real",1:"Fake"}, .7310586),
            (siglip_detector, "siglip", {0:"Fake",1:"Real"}, .2689414),
        ]:
            processor = MagicMock()
            processor.return_value.to.return_value = {}
            model = MagicMock()
            model.config.id2label = labels
            model.return_value = SimpleNamespace(logits=torch.tensor([[0.,1.]]))
            with patch.object(module, name+"_processor",processor), patch.object(module, name+"_model",model):
                self.assertAlmostEqual(module.get_fake_prob(None), expected)

    def test_api(self):
        from backend.app.api.routes import router
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        app = FastAPI()
        app.include_router(router)
        client = TestClient(app)
        def post(raw):
            return client.post("/detect/image",files={"file":("sample.png",raw,"image/png")})
        self.assertEqual(post(b"invalid").status_code,400)
        stream = io.BytesIO()
        Image.new("RGB",(32,32)).save(stream,"PNG")
        with (patch("models.image.ensemble.detect_face",side_effect=lambda im:(im,False)),
             patch("models.image.ensemble.vit_fake_prob",return_value=.44),
             patch("models.image.ensemble.siglip_fake_prob",return_value=.44)):
            response = post(stream.getvalue())
            self.assertEqual(response.status_code,200)
            result = response.json()["verdict"]
            self.assertIsNone(result["is_fake"])
            self.assertAlmostEqual(result["fake_score"],.44)
            self.assertEqual(result["label"],"uncertain")


class Pilot(unittest.TestCase):
    def test_training_uses_validation_checkpoint(self):
        from scripts.train_head import fit_head
        import torch
        x = torch.tensor([[1.],[-1.]])
        y = torch.tensor([0,1])
        head = torch.nn.Linear(1,2,bias=False)
        torch.nn.init.zeros_(head.weight)
        epoch, trace = fit_head(head,(x,y),(x,1-y),epochs=3)
        self.assertLess(trace[-1]["train_loss"],trace[0]["train_loss"])
        self.assertEqual(epoch,0)
        self.assertEqual(head.weight.abs().sum().item(),0)

    def test_controlled_pair(self):
        from scripts.portrait_pilot import pairs
        from scripts.image_data import digest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "photo.jpg"
            Image.frombytes("RGB",(64,64),random.Random(5).randbytes(12288)).save(path)
            source = dict(path=path.name, source="fixture",source_ids=["photo"],
                          expected_sha256=digest(path.read_bytes()),label="real")
            original, edit = pairs(root,source)
            self.assertEqual(original["source_ids"],edit["source_ids"])
            self.assertEqual(original["parent_sha256"],edit["parent_sha256"])
            self.assertNotEqual(original["expected_sha256"],edit["expected_sha256"])
            self.assertEqual(edit["label"],"fake")


class ExpandedDataset(unittest.TestCase):
    def test_editor_disjoint(self):
        from scripts.paired_manifest import partition, UNSEEN
        pair = [dict(dataset='OpenFake',source_ids=['same'],edit_model=UNSEEN,label=label)
                for label in ('real','fake')]
        self.assertEqual({r['dataset'] for r in partition(pair)}, {'OpenFake-LongCat'})
        with self.assertRaises(ValueError):
            partition([dict(pair[0],dataset='OpenFake')])

    def test_training_label_order(self):
        from scripts.train_head import encode_samples
        from types import SimpleNamespace
        import torch
        class Inputs(dict):
            def to(self,device):
                return self
        model = SimpleNamespace(vit=lambda **kw: SimpleNamespace(last_hidden_state=torch.ones(2,1,3)))
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'fixture.png'
            Image.new('RGB',(12,12)).save(path)
            with patch('scripts.train_head.ensemble.face_input',side_effect=lambda im:(im,False)):
                for fake_id in (0,1):
                    vectors,labels=encode_samples(model,lambda **kw: Inputs(),[(path,0),(path,1)],'cpu',2,fake_id)
                    self.assertEqual(labels.tolist(),[fake_id,1-fake_id])
                    self.assertEqual(vectors.shape,(2,3))

    def test_frozen_check_rejects_wrong_phase(self):
        from scripts.heldout_report import check
        with self.assertRaises(ValueError):
            check({},{"phase":"test"},{"phase":"validation"})
