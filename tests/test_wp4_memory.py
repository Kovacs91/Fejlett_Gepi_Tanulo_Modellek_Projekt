"""No Torch kernels: check actual notebook allocation logic with synthetic tensors."""
import ast
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from wp4.replay_budget import load_plan, replay_memory_report

ROOT = Path(__file__).resolve().parents[1]


class TensorStub:
    def __init__(self, count, elements_per_sample=1, item_bytes=4):
        self.shape = (count,)
        self.elements_per_sample = elements_per_sample
        self.item_bytes = item_bytes
    def numel(self): return self.shape[0] * self.elements_per_sample
    def element_size(self): return self.item_bytes
    def clone(self): return TensorStub(self.shape[0], self.elements_per_sample, self.item_bytes)
    def __getitem__(self, key):
        count = len(range(self.shape[0])[key])
        return TensorStub(count, self.elements_per_sample, self.item_bytes)


def notebook_cells(): return json.loads((ROOT/"main.ipynb").read_text())["cells"]


def actual_buffer_class():
    code = next("".join(c["source"]) for c in notebook_cells()
                if c["cell_type"]=="code" and "class ExemplarBuffer:" in "".join(c["source"]))
    node = next(n for n in ast.parse(code).body if isinstance(n, ast.ClassDef))
    # Random sampling and tensor materialization are not under test here.
    namespace = {"np":SimpleNamespace(random=SimpleNamespace(RandomState=lambda seed:object()))}
    exec(compile(ast.Module(body=[node],type_ignores=[]),"actual notebook ExemplarBuffer","exec"),namespace)
    class AllocationBuffer(namespace["ExemplarBuffer"]):
        def _select_class_balanced(self,dataset,budget): return list(range(min(len(dataset),budget)))
        def _materialize(self,dataset,indices):
            return TensorStub(len(indices),2352,4),TensorStub(len(indices),1,8)
    return AllocationBuffer


class MemoryTests(unittest.TestCase):
    def test_actual_payload_accounts_for_dtype_and_labels(self):
        store={"a":{"x":TensorStub(3,2352,2),"y":TensorStub(3,1,8)}}
        r=replay_memory_report(store,{"a":10},["a"],5,{"a":[0,2,4]})
        self.assertEqual(r["image_tensor_bytes"],3*2352*2)
        self.assertEqual(r["label_tensor_bytes"],24)
        self.assertEqual(r["buffer_tensor_bytes"],3*2352*2+24)
        self.assertEqual(r["relative_ratio_percent"],30.0)
        self.assertEqual(r["sample_indices_per_task"],{"a":[0,2,4]})
        self.assertIn("excludes",r["memory_scope"])

    def test_capacity_and_manifest_errors(self):
        good={"a":{"x":TensorStub(3),"y":TensorStub(3)}}
        cases=[(good,{"a":10},["a"],2,{"a":[0,1,2]}),
               (good,{},["a"],3,{"a":[0,1,2]}),
               (good,{"a":10},["a","a"],3,{"a":[0,1,2]}),
               (good,{"a":10},["a"],3,{"a":[0,0,2]}),
               (good,{"a":10},["a"],3,{"a":[0,1,10]}),
               (good,{"a":10},["a"],3,{"a":[0,1]})]
        for args in cases:
            with self.subTest(args=args),self.assertRaises(ValueError): replay_memory_report(*args)

    def test_actual_notebook_buffer_never_exceeds_capacity(self):
        Buffer=actual_buffer_class()
        for capacity in [5,7,200,1000,2000]:
            buf=Buffer(capacity)
            for i in range(5):
                buf.add_task(str(i),range(3000))
                report=buf.memory_report([str(j) for j in range(i+1)])
                self.assertLessEqual(report["stored_samples"],capacity)
                self.assertEqual(report["buffer_tensor_bytes"],report["stored_samples"]*(2352*4+8))
                self.assertLessEqual(max(report["stored_per_task"].values()),capacity//(i+1))
                self.assertEqual(report["cumulative_train_samples"],3000*(i+1))

    def test_actual_notebook_buffer_rejects_invalid_or_unrepresentable_budget(self):
        Buffer=actual_buffer_class()
        for capacity in [0,-1,True,2.5]:
            with self.subTest(capacity=capacity),self.assertRaises(ValueError): Buffer(capacity)
        buf=Buffer(1);buf.add_task("a",range(10));before=buf.memory_report(["a"])
        with self.assertRaises(ValueError):buf.add_task("b",range(10))
        self.assertEqual(buf.memory_report(["a"]),before)
        with self.assertRaises(ValueError):buf.add_task("a",range(10))
        with self.assertRaises(ValueError):Buffer(5).add_task("empty",range(0))

    def test_all_notebook_code_cells_parse(self):
        for index,c in enumerate(notebook_cells()):
            if c["cell_type"]=="code":ast.parse("".join(c["source"]),filename=f"cell {index}")

    def test_notebook_entrypoint_routes_results_and_restores_on_error(self):
        code="".join(notebook_cells()[-1]["source"])
        node=next(n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef))
        calls=[]
        def execute(plan,path,runner,single_reference):
            calls.append((plan,path,single_reference,namespace["RESULT_DIR"]))
            raise RuntimeError("synthetic failure; no training")
        namespace={"Path":Path,"RESULT_DIR":"old results","WP4_BUDGET_PLAN":{"synthetic":True},
                   "execute_plan":execute,"run_continual_experiment":object()}
        exec(compile(ast.Module(body=[node],type_ignores=[]),"actual WP4 entrypoint","exec"),namespace)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"new"
            with self.assertRaises(RuntimeError):namespace["run_wp4_replay_budgets"](path)
            self.assertFalse(path.exists())
            self.assertEqual(calls[0][3],str(path.resolve()))
            self.assertIsNone(calls[0][2])
        self.assertEqual(namespace["RESULT_DIR"],"old results")

    def test_preview_cell_does_not_start_training(self):
        cells=notebook_cells()
        cfg_code="".join(cells[28]["source"])
        assignments=[x for x in ast.parse(cfg_code).body if isinstance(x,ast.Assign)
                     and any(isinstance(t,ast.Name) and t.id in {"WP3_TASK_ORDER","WP3_TASK_CLASSES","WP3_CONFIG"} for t in x.targets)]
        namespace={"print":lambda *a,**k:None,"__name__":"preview"}
        exec(compile(ast.Module(body=assignments,type_ignores=[]),"actual WP3 config","exec"),namespace)
        before=copy.deepcopy(namespace["WP3_CONFIG"])
        original=Path.cwd()
        try:
            import os
            os.chdir(ROOT)
            exec(compile("".join(cells[-1]["source"]),"WP4 preview","exec"),namespace)
        finally:os.chdir(original)
        self.assertEqual(namespace["WP3_CONFIG"],before)
        self.assertEqual(len(namespace["WP4_BUDGET_PLAN"]["runs"]),3)
        self.assertTrue(callable(namespace["run_wp4_replay_budgets"]))


if __name__=="__main__":unittest.main()
