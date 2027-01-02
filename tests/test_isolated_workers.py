"""Selected-run APIs: synthetic data, untrained models; no optimizer or backward."""
import contextlib
import io
import json
from pathlib import Path, PureWindowsPath
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from wp4.comparison_plan import comparison_plan, execute_comparison_plan
from wp4.train import run_final as run_wp4
from wp5.train import run_final as run_wp5
from wp5.plan import final_plan
from wp123.references import reference_plan, run_references
from wp4_comparison_fixtures import plan_fixture as wp4_plan, write_run as wp4_write
from wp5_final_fixtures import plan_fixture as wp5_plan, make_similarity, tiny_model, write_run as wp5_write


class IsolatedWorkerTests(unittest.TestCase):
    def test_windows_source_manifest_matches_reference_posix_keys(self):
        from wp4.train import source_hashes
        root=PureWindowsPath('C:/project')
        with patch('wp4.train.file_hash',return_value='a'*64):
            hashes=source_hashes(root,[root/'main.ipynb',root/'wp4/early_stopping.py'])
        self.assertEqual(hashes,{'main.ipynb':'a'*64,'wp4/early_stopping.py':'a'*64})

    def test_invalid_indices_rejected_before_runtime_or_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for index in (True,False,0,-1,999,1.0):
                with patch('wp4.train.load_runtime') as a,patch('wp5.train.load_runtime') as b,patch('wp123.references.load_runtime') as c:
                    with self.assertRaises(ValueError):run_wp4(comparison_plan(),root/'w4',root,only_index=index)
                    with self.assertRaises(ValueError):run_wp5(final_plan(),root/'w5',root,root,only_index=index)
                    with self.assertRaises(ValueError):run_references(reference_plan(),root/'refs',root,only_index=index)
                    a.assert_not_called();b.assert_not_called();c.assert_not_called()
            self.assertEqual(list(root.iterdir()),[])

    def test_executor_keeps_complete_plan_and_original_run_index(self):
        plan=comparison_plan();selected=7;run=plan['runs'][selected-1];calls=[]
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/'selected'
            def stub(**kw):
                calls.append(kw)
                for name in run['output_files']:(output/name).write_text('synthetic')
                (output/run['output_files'][1]).write_text(json.dumps({'method':kw['method'],'seed':kw['seed'],'task_order':kw['task_order'],'config':kw['cfg']}))
            statuses=execute_comparison_plan(plan,output,stub,only_index=selected)
            self.assertEqual(len(calls),1);self.assertEqual(len(statuses),1)
            self.assertEqual(json.loads((output/'plan.json').read_text()),plan)
            self.assertEqual([p.name for p in output.glob('run*_status.json')],['run007_status.json'])
            self.assertEqual(calls[0]['seed'],run['seed']);self.assertEqual(calls[0]['cfg'],run['config'])

    def test_wp4_selected_worker_saves_checkpoint_without_full_grid_claim(self):
        import torch
        import numpy as np
        plan=wp4_plan();selected=8;run=plan['runs'][selected-1];current={}
        old_threads=torch.get_num_threads();old_det=torch.are_deterministic_algorithms_enabled()
        try:
            with tempfile.TemporaryDirectory() as temp:
                root=Path(temp);output=root/'wp4'
                rt={'torch':torch,'plt':Mock(),'EWC':lambda *a,**k:SimpleNamespace(fisher={'x':torch.zeros(100)},star={'x':torch.zeros(100)}),
                    'get_cl_data':lambda t,*a:{'test_loader':t,'info':{'task':'multi-class'}},'get_criterion':lambda t:None}
                def stub(**kw):
                    matrix,log=wp4_write(output,run,selected,status=False,resources=False);current['matrix']=matrix
                    model=tiny_model(torch,kw['method'],kw['cfg']['task_classes'])
                    if kw['method']=='ewc':rt['EWC']()
                    return {'model':model,'R_matrix':np.asarray(matrix),'run_log':log}
                rt['run_continual_experiment']=Mock(side_effect=stub)
                rt['evaluate_detailed']=lambda m,l,*a,eval_task:{'accuracy':current['matrix'][-1][['a','b'].index(eval_task)]}
                # Fixture's tiny_model dimensions differ from WP4 fixture; use its exact accounting model.
                class Tiny(torch.nn.Module):
                    def __init__(self):
                        super().__init__();self.backbone=torch.nn.Linear(10,10,bias=False)
                        self.heads=torch.nn.ModuleDict({'a':torch.nn.Linear(3,2,bias=False),'b':torch.nn.Linear(3,3,bias=False)})
                        self.register_buffer('dummy',torch.zeros(3))
                def exact(**kw):
                    result=stub(**kw);result['model']=Tiny();return result
                rt['run_continual_experiment']=Mock(side_effect=exact)
                with patch('wp4.train.load_runtime',return_value=rt),patch('wp4.train.bind_data_root'),patch('wp4.train.audit_data',return_value={'synthetic':True}),patch('torch.optim.Adam') as optimizer,patch('torch.Tensor.backward') as backward,contextlib.redirect_stdout(io.StringIO()):
                    statuses=run_wp4(plan,output,root/'data',threads=1,only_index=selected)
                optimizer.assert_not_called();backward.assert_not_called();self.assertEqual(len(statuses),1)
                rt['run_continual_experiment'].assert_called_once()
                self.assertTrue((output/'run008_status.json').exists());self.assertEqual(len(list(output.glob('*_final.pt'))),1)
                self.assertFalse((output/'verification.json').exists())
        finally:torch.set_num_threads(old_threads);torch.use_deterministic_algorithms(old_det)

    def test_wp5_selected_worker_uses_original_seed_and_is_not_complete_grid(self):
        import torch
        import numpy as np
        plan=wp5_plan();selected=8;run=plan['runs'][selected-1];seeds=[];current={}
        old_threads=torch.get_num_threads();old_det=torch.are_deterministic_algorithms_enabled()
        try:
            with tempfile.TemporaryDirectory() as temp:
                root=Path(temp);similarity=make_similarity(root/'data',root/'similarity',plan);output=root/'wp5'
                rt={'torch':torch,'plt':Mock(),'EWC':lambda *a,**k:SimpleNamespace(fisher={'x':torch.zeros(9)},star={'x':torch.zeros(9)}),
                    'set_seed':seeds.append,'get_cl_data':lambda t,*a:{'test_loader':t,'info':{'task':'multi-class'}},'get_criterion':lambda t:None}
                def stub(**kw):
                    model=tiny_model(torch,kw['method'],kw['cfg']['task_classes']);matrix,log=wp5_write(output,run,model,torch)
                    if kw['method']=='ewc':rt['EWC']()
                    current.update(matrix=matrix,tasks=kw['task_order'])
                    return {'model':model,'R_matrix':np.asarray(matrix),'run_log':log}
                rt['run_continual_experiment']=Mock(side_effect=stub)
                rt['evaluate_detailed']=lambda m,l,*a,eval_task:{'accuracy':current['matrix'][-1][current['tasks'].index(eval_task)]}
                data={'datasets':{t:{'sha256':r['sha256']} for t,r in similarity['datasets'].items()}}
                with patch('wp5.train.load_runtime',return_value=rt),patch('wp5.train.bind_data_root'),patch('wp5.train.audit_data',return_value=data),patch('torch.optim.Adam') as optimizer,patch('torch.Tensor.backward') as backward,contextlib.redirect_stdout(io.StringIO()):
                    statuses=run_wp5(plan,output,root/'data',root/'similarity',threads=1,only_index=selected)
                optimizer.assert_not_called();backward.assert_not_called();self.assertEqual(len(statuses),1);self.assertEqual(seeds,[run['seed']])
                self.assertTrue((output/'run008_status.json').exists());self.assertFalse((output/'verification.json').exists());self.assertFalse((output/'analysis').exists())
        finally:torch.set_num_threads(old_threads);torch.use_deterministic_algorithms(old_det)

    def test_reference_selected_random_init_never_fits_or_claims_full_grid(self):
        import torch
        plan=reference_plan();selected=2;record=plan['records'][selected-1];self.assertEqual(record['kind'],'random_init')
        old_threads=torch.get_num_threads();old_det=torch.are_deterministic_algorithms_enabled()
        try:
            with tempfile.TemporaryDirectory() as temp:
                root=Path(temp);out=root/'refs';rt={'torch':torch,'plt':Mock(),'set_seed':Mock(),
                    'get_cl_data':lambda t,*a:{'test_loader':t,'info':{'task':'multi-class'}},'get_criterion':lambda t:None,'evaluate_detailed':lambda *a,**k:{'accuracy':50.}}
                data={'datasets':{t:{'split_counts':{'test':5}} for t in record['tasks']}}
                with patch('wp123.references.load_runtime',return_value=rt),patch('wp123.references.bind_data_root'),patch('wp123.references.audit_data',return_value=data),patch('wp123.references._new_model',return_value=tiny_model(torch,record['model_family'],plan['config']['task_classes'])),patch('wp123.references._fit') as fit,patch('torch.Tensor.backward') as backward,contextlib.redirect_stdout(io.StringIO()):
                    result=run_references(plan,out,root/'data',threads=1,only_index=selected)
                fit.assert_not_called();backward.assert_not_called();rt['set_seed'].assert_called_once_with(record['seed'])
                self.assertEqual(result['scope'],'single_record_pending_full_validation');self.assertEqual(len(list(out.glob('reference*.json'))),1)
                self.assertTrue((out/(record['name']+'.pt')).exists());self.assertFalse((out/'verification.json').exists())
        finally:torch.set_num_threads(old_threads);torch.use_deterministic_algorithms(old_det)
