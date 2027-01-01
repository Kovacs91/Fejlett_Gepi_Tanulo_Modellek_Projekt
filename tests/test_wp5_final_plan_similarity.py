import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
from wp5.plan import final_plan,validate_plan
from wp5.similarity import sample_indices,histogram_wasserstein,cosine_distance,measure,validate_similarity,_dataset
from wp5.train import run_final
from wp5_final_fixtures import plan_fixture,make_similarity,TASKS

ROOT=Path(__file__).resolve().parents[1]


class FinalPlanSimilarityTests(unittest.TestCase):
    def test_final_plan_has_sixty_fixed_runs_and_original_protocol(self):
        plan=final_plan();validate_plan(plan)
        self.assertEqual(len(plan["runs"]),60)
        self.assertEqual(plan["study"]["seeds"],[42,43,44])
        for r in plan["runs"]:
            self.assertEqual(r["config"]["epochs_per_task"],10);self.assertFalse(r["config"]["eval_drop_last"])
            self.assertEqual(r["config"]["early_stopping"]["patience"],3)
            self.assertEqual(r["config"]["task_classes"],plan["base_config"]["task_classes"])
        self.assertEqual(len({r["experiment_name"] for r in plan["runs"]}),60)

    def test_incomplete_altered_and_duplicate_grids_rejected(self):
        for change in (lambda p:p["runs"].pop(),lambda p:p["runs"][0]["config"].update(epochs_per_task=1),
                       lambda p:p["study"].update(seeds=[42,43]),lambda p:p["study"]["orders"].update(random_order_1=["a","b","c"]),
                       lambda p:p["study"]["similarity"].update(seed=True)):
            plan=plan_fixture();change(plan)
            with self.assertRaises(ValueError):validate_plan(plan)

    def test_hand_computed_pixel_distance_and_cosine(self):
        a=[0]*256;b=[0]*256;a[0]=1;b[255]=1
        self.assertAlmostEqual(histogram_wasserstein(a,b),1)
        self.assertEqual(histogram_wasserstein(a,a),0)
        self.assertAlmostEqual(cosine_distance([1,0],[0,1]),1)
        self.assertAlmostEqual(cosine_distance([1,0],[2,0]),0)
        with self.assertRaises(ValueError):cosine_distance([0,0],[1,0])
        with self.assertRaises(ValueError):histogram_wasserstein([0]*256,b)

    def test_sampling_reproducible_unique_order_independent_and_seed_sensitive(self):
        a=sample_indices(100,10,42,"a")
        sample_indices(100,10,42,"b")
        self.assertEqual(a,sample_indices(100,10,42,"a"));self.assertEqual(len(set(a)),10)
        self.assertNotEqual(a,sample_indices(100,10,43,"a"))
        self.assertEqual(sample_indices(2,10,42,"a"),[0,1])
        with self.assertRaises(ValueError):sample_indices(100,2,True,"a")

    def test_pixel_measurement_provenance_and_readonly_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);plan=plan_fixture()
            with patch("wp5.similarity._feature_encoder") as encoder:
                m=make_similarity(root/"data",root/"similarity",plan)
            encoder.assert_not_called();self.assertIsNone(m["feature"])
            self.assertEqual(validate_similarity(root/"similarity",plan),m)
            self.assertEqual(m["split"],"train");self.assertEqual({r["selected_samples"] for r in m["datasets"].values()},{2})
            self.assertNotIn(b"\r\n",(root/"similarity/similarity_manifest.json").read_bytes())
            before={p.name:p.read_bytes() for p in (root/"data").iterdir()}
            with self.assertRaises(FileExistsError):measure(TASKS,root/"data",root/"similarity",2,42)
            self.assertEqual(before,{p.name:p.read_bytes() for p in (root/"data").iterdir()})

    def test_dataset_constructor_is_train_only_and_never_downloads(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);path=root/"a.npz";path.write_bytes(b"synthetic")
            from wp4.data import file_hash
            info={"python_class":"Fake","MD5":file_hash(path,"md5"),"n_samples":{"train":7},"url":"synthetic"}
            constructor=Mock(return_value=[None]*7);module=SimpleNamespace(INFO={"a":info},Fake=constructor)
            with patch.dict(sys.modules,{"medmnist":module}):_dataset("a",root)
            constructor.assert_called_once_with(root=str(root),split="train",size=28,download=False,as_rgb=True)
            path.write_bytes(b"corrupt");constructor.reset_mock()
            with patch.dict(sys.modules,{"medmnist":module}),self.assertRaisesRegex(ValueError,"checksum"):_dataset("a",root)
            constructor.assert_not_called()

    def test_modified_distance_or_sampling_rejected_before_training_runtime(self):
        for corruption in ("distance","indices","split","seed"):
            with self.subTest(corruption=corruption),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);plan=plan_fixture();make_similarity(root/"data",root/"similarity",plan)
                path=root/"similarity/similarity_manifest.json";m=json.loads(path.read_text(encoding="utf-8"))
                if corruption=="distance":(root/"similarity/task_pixel_wasserstein_matrix.csv").write_bytes(b"corrupt")
                elif corruption=="indices":m["datasets"]["a"]["sample_indices"]=[0,0]
                elif corruption=="split":m["split"]="test"
                else:m["seed"]=43
                path.write_text(json.dumps(m),encoding="utf-8")
                with patch("wp5.train.load_runtime") as runtime,self.assertRaises(ValueError):
                    run_final(plan,root/"run",root/"data",root/"similarity")
                runtime.assert_not_called();self.assertFalse((root/"run").exists())

    def test_missing_dataset_or_weights_never_creates_results(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with self.assertRaises((FileNotFoundError,KeyError)):measure(["pathmnist","dermamnist"],root,root/"missing")
            self.assertFalse((root/"missing").exists())
            with self.assertRaises(FileNotFoundError):measure(TASKS,root,root/"missing_weights",weights_path=root/"no.pth")
            self.assertFalse((root/"missing_weights").exists())

    def test_preview_cli_imports_no_torch_and_creates_no_state(self):
        code="import sys;sys.modules['torch']=None;from wp5.train import main;main()"
        result=subprocess.run([sys.executable,"-B","-c",code],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr);self.assertEqual(len(json.loads(result.stdout)["runs"]),60)
        result=subprocess.run([sys.executable,"-B","-m","wp5.train","--train"],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(result.returncode,2);self.assertIn("--output-dir",result.stderr)


    def test_optional_encoder_uses_local_checkpoint_preprocessing_and_inference_only(self):
        import torch
        import numpy as np
        from wp5.similarity import _feature_encoder
        old_threads=torch.get_num_threads();old_determinism=torch.are_deterministic_algorithms_enabled()
        observed=[]
        class Tiny(torch.nn.Module):
            def __init__(self):super().__init__();self.fc=torch.nn.Linear(3,3)
            def forward(self,x):observed.append(torch.is_grad_enabled());return self.fc(x.mean(dim=(2,3)))
        try:
            with tempfile.TemporaryDirectory() as temp:
                path=Path(temp)/"synthetic_weights.pth";tiny=Tiny();torch.save(tiny.state_dict(),path)
                # Synthetic hash/model only. This exercises the real offline loader and inference path.
                with patch("wp5.similarity.file_hash",return_value="f37072fd"+"0"*56), \
                     patch("torchvision.models.resnet18",return_value=tiny) as model, \
                     patch("torch.optim.Adam") as optimizer,patch("torch.Tensor.backward") as backward:
                    encoder,info=_feature_encoder(path,"cpu",1)
                    features=encoder(np.full((2,28,28),35,dtype=np.uint8))
                model.assert_called_once_with(weights=None);optimizer.assert_not_called();backward.assert_not_called()
                self.assertEqual(observed,[False]);self.assertEqual(len(features),3)
                self.assertTrue(info["inference_only"]);self.assertIn("ImageClassification",info["preprocessing"])
                self.assertTrue(all(p.grad is None for p in tiny.parameters()))
                with patch("torchvision.models.resnet18") as model,self.assertRaisesRegex(ValueError,"official ResNet"):
                    _feature_encoder(path,"cpu",1)
                model.assert_not_called()
        finally:torch.set_num_threads(old_threads);torch.use_deterministic_algorithms(old_determinism)


    def test_optional_feature_distance_requires_encoder_provenance(self):
        import numpy as np
        info={"weights":"ResNet18 IMAGENET1K_V1","weights_sha256":"f37072fd"+"0"*56,
              "preprocessing":"synthetic fixture","inference_only":True}
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);plan=plan_fixture()
            with patch("wp5.similarity._feature_encoder",return_value=(lambda images:[float(np.mean(images)),1.0],info)):
                m=make_similarity(root/"data",root/"similarity",plan,weights_path=root/"synthetic.pth")
            self.assertEqual(set(m["distance_files"]),{"pixel_wasserstein","feature_cosine"})
            validate_similarity(root/"similarity",plan)
            path=root/"similarity/similarity_manifest.json";m["feature"]=None
            path.write_text(json.dumps(m),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"encoder provenance"):validate_similarity(root/"similarity",plan)

    def test_future_wp5_git_attributes_do_not_change_wp4_artifacts(self):
        result=subprocess.run(["git","check-attr","text","--","results/wp5_final_test/plan.json",
                               "results/wp5_similarity_test/similarity_manifest.json","results/wp4_example/plan.json"],
                              cwd=ROOT,capture_output=True,text=True,check=True)
        lines=result.stdout.splitlines()
        self.assertTrue(lines[0].endswith("text: unset"));self.assertTrue(lines[1].endswith("text: unset"))
        self.assertTrue(lines[2].endswith("text: unspecified"))
