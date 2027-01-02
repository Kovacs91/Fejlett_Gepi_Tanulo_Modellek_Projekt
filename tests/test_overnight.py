"""Unattended control flow with fake workers/artifacts. No training or downloads."""
import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import overnight as o
from wp4_comparison_fixtures import write_suite


class OvernightTests(unittest.TestCase):
    def test_complete_plan_and_import_are_training_free(self):
        p=o.build_plan();self.assertEqual(len(p['jobs']),108);self.assertEqual(p['training_jobs'],99);self.assertEqual(p['random_init_jobs'],9)
        self.assertEqual(len({j['id'] for j in p['jobs']}),108)
        self.assertEqual(len(p['references']['records']),27);self.assertEqual(len(p['wp4']['runs']),21);self.assertEqual(len(p['wp5']['runs']),60)
        script='import sys;import overnight;assert len(overnight.build_plan()["jobs"])==108;assert "torch" not in sys.modules'
        r=subprocess.run([sys.executable,'-B','-c',script],cwd=o.ROOT,capture_output=True,text=True)
        self.assertEqual(r.returncode,0,r.stderr)

    def test_source_inventory_is_fresh_and_detects_added_deleted_modified_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'wp4').mkdir();(root/'configs').mkdir();(root/'overnight.py').write_text('x')
            (root/'wp4/a.py').write_text('a');(root/'configs/a.json').write_text('{}')
            with patch.object(o,'ROOT',root):
                original=o.source_inventory();o.check_sources(original)
                for change in ('add','delete','modify'):
                    if change=='add':(root/'wp4/new.py').write_text('new')
                    elif change=='delete':(root/'wp4/a.py').unlink()
                    else:(root/'configs/a.json').write_text('{"changed":true}')
                    with self.assertRaisesRegex(ValueError,'changed'):o.check_sources(original)
                    if change=='add':(root/'wp4/new.py').unlink()
                    elif change=='delete':(root/'wp4/a.py').write_text('a')

    def test_notebook_autosave_outputs_are_allowed_but_source_changes_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'overnight.py').write_text('x');nb={'cells':[{'cell_type':'code','source':['RUN_ALL=True\n'],'execution_count':None,'outputs':[]}]}
            path=root/'active.ipynb';path.write_text(json.dumps(nb))
            with patch.object(o,'ROOT',root):
                original=o.source_inventory();nb['cells'][0].update(execution_count=3,outputs=[{'text':'progress'}]);path.write_text(json.dumps(nb))
                o.check_sources(original)
                nb['cells'][0]['source']=['RUN_ALL=False\n'];path.write_text(json.dumps(nb))
                with self.assertRaisesRegex(ValueError,'changed'):o.check_sources(original)

    def test_real_subprocess_has_no_stdin_and_exclusive_log(self):
        with tempfile.TemporaryDirectory() as temp:
            log=Path(temp)/'worker.log'
            r=o.run_process([sys.executable,'-B','-c','import sys;assert sys.stdin.read()=="";print("no prompt")'],log,10)
            self.assertEqual(r['returncode'],0);self.assertFalse(r['timed_out']);self.assertIn(b'no prompt',log.read_bytes())
            original=log.read_bytes()
            with self.assertRaises(FileExistsError):o.run_process([sys.executable,'-c','pass'],log,10)
            self.assertEqual(log.read_bytes(),original)

    def test_real_timeout_reaps_worker_before_following_job(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            r=o.run_process([sys.executable,'-B','-c','import time;time.sleep(30)'],root/'timeout.log',.15)
            self.assertTrue(r['timed_out']);self.assertNotEqual(r['returncode'],0);self.assertLess(r['wall_seconds'],10)
            r=o.run_process([sys.executable,'-B','-c','print("next independent job")'],root/'next.log',10)
            self.assertEqual(r['returncode'],0)

    def test_worker_environment_has_determinism_and_no_interactive_backend(self):
        env=o._worker_environment();self.assertEqual(env['CUBLAS_WORKSPACE_CONFIG'],':4096:8')
        self.assertEqual(env['PYTHONHASHSEED'],'0');self.assertEqual(env['MPLBACKEND'],'Agg')

    def test_windows_timeout_uses_tree_kill_and_reaps_before_return(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        process=Mock();process.pid=123;process.wait.side_effect=[subprocess.TimeoutExpired('fake',.1),-9];process.poll.return_value=-9
        with tempfile.TemporaryDirectory() as temp,patch.object(o,'os',SimpleNamespace(name='nt')),patch.object(o.subprocess,'CREATE_NEW_PROCESS_GROUP',512,create=True),patch.object(o.subprocess,'Popen',return_value=process) as popen,patch.object(o.subprocess,'run',return_value=SimpleNamespace(returncode=0)) as kill:
            result=o.run_process(['fake'],Path(temp)/'log',.1)
        self.assertTrue(result['timed_out']);self.assertEqual(process.wait.call_count,2)
        self.assertEqual(kill.call_args.args[0],['taskkill','/PID','123','/T','/F']);self.assertEqual(popen.call_args.kwargs['creationflags'],512)

    def test_missing_executable_is_distinct_from_process_termination_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(o.WorkerLaunchError):o.run_process([str(Path(temp)/'missing_executable')],Path(temp)/'log',1)

    def test_windows_uncertain_tree_termination_stops_admission(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        process=Mock();process.pid=123;process.wait.side_effect=[subprocess.TimeoutExpired('fake',.1),-9];process.poll.return_value=-9
        with tempfile.TemporaryDirectory() as temp,patch.object(o,'os',SimpleNamespace(name='nt')),patch.object(o.subprocess,'CREATE_NEW_PROCESS_GROUP',512,create=True),patch.object(o.subprocess,'Popen',return_value=process),patch.object(o.subprocess,'run',return_value=SimpleNamespace(returncode=1)):
            with self.assertRaisesRegex(RuntimeError,'termination was not confirmed'):o.run_process(['fake'],Path(temp)/'log',.1)

    def test_preflight_preserves_wrong_existing_dataset_without_download(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        tasks=o.build_plan()['wp5']['base_config']['task_order'];info={t:{'MD5':'expected','python_class':'Fake'} for t in tasks}
        download=Mock();module=SimpleNamespace(INFO=info,Fake=download)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);bad=root/(tasks[0]+'.npz');bad.write_bytes(b'preserve invalid existing data')
            with patch.dict(sys.modules,{'medmnist':module}),patch('wp4.cuda.preflight',return_value={}),patch('wp4.data.file_hash',return_value='wrong'),patch('wp4.runtime.load_runtime') as loader:
                with self.assertRaisesRegex(ValueError,'preserved'):o._preflight(root,6,True)
            self.assertEqual(bad.read_bytes(),b'preserve invalid existing data');download.assert_not_called();loader.assert_not_called()

    def test_preflight_only_downloads_missing_official_data_with_no_training(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        tasks=o.build_plan()['wp5']['base_config']['task_order'];info={t:{'MD5':'expected','python_class':'Fake'} for t in tasks}
        download=Mock();module=SimpleNamespace(INFO=info,Fake=download);torch=SimpleNamespace(set_num_threads=Mock())
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/(tasks[0]+'.npz')).write_bytes(b'existing')
            with patch.dict(sys.modules,{'medmnist':module}),patch('wp4.cuda.preflight',return_value={}),patch('wp4.data.file_hash',return_value='expected'),patch('wp4.runtime.load_runtime',return_value={'torch':torch}),patch('wp4.data.bind_data_root') as bind,patch('wp4.data.audit_data',return_value={'verified':True}):
                result=o._preflight(root,6,True)
            self.assertEqual(result['data'],{'verified':True});self.assertEqual(download.call_count,4)
            self.assertTrue(all(c.kwargs['download'] is True and c.kwargs['split']=='train' for c in download.call_args_list));bind.assert_called_once_with({'torch':torch},root,download=False)
            self.assertEqual((root/(tasks[0]+'.npz')).read_bytes(),b'existing')

    def fake_suite(self,root,failures=None,similarity_ok=True,launch_error=False):
        calls=[];count={};failures=failures or {}
        def invoke(session,phase,index,payload,*args):
            calls.append((phase,index));key=(phase,index);count[key]=count.get(key,0)+1
            if phase in ('preflight','similarity'):return {'returncode':0 if phase!='similarity' or similarity_ok else 1,'timed_out':False}
            if launch_error and index==1 and phase=='references':raise o.WorkerLaunchError('synthetic launch failure')
            fail=count[key]<=failures.get(key,0)
            return {'returncode':1 if fail else 0,'timed_out':False}
        phases=[]
        def collect(session,phase,successful):
            phases.append(phase);expected=[j for j in o.build_plan()['jobs'] if j['phase']==phase]
            got=[j for j in successful if j['phase']==phase]
            return {'status':'completed' if len(got)==len(expected) else 'incomplete','directory':str(root/phase)}
        with patch.object(o,'_invoke',side_effect=invoke),patch.object(o,'collect_phase',side_effect=collect),patch.object(o,'create_reports',return_value={name:{'status':'completed'} for name in o.REQUIRED_REPORTS}),contextlib.redirect_stdout(io.StringIO()):
            result=o.run_suite(root/'session',root/'data',min_free_gib=0)
        return result,calls,phases

    def test_full_grid_transient_retry_then_all_jobs_complete(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);r,calls,phases=self.fake_suite(root,{('references',1):1})
            self.assertEqual(r['status'],'completed');self.assertEqual(len(r['jobs']),108)
            self.assertEqual(calls.count(('references',1)),2);self.assertEqual(len(r['jobs'][0]['attempts']),2)
            self.assertEqual(phases,['references','wp4','wp5']);self.assertTrue((root/'session/OSSZEFOGLALO.md').exists())
            self.assertTrue((root/'session/progress_108.json').exists());self.assertFalse((root/'data').exists())
            self.assertEqual(json.loads((root/'session/session_result.json').read_text())['status'],'completed')

    def test_permanent_failure_preserves_attempts_and_continues_independent_jobs(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);r,calls,_=self.fake_suite(root,{('wp4',1):99})
            self.assertEqual(r['status'],'incomplete');self.assertEqual(calls.count(('wp4',1)),2);self.assertIn(('wp5',60),calls)
            self.assertEqual(r['phases']['wp4']['status'],'incomplete')
            self.assertTrue((root/'session/wp4_001_attempt1/process.json').exists());self.assertTrue((root/'session/wp4_001_attempt2/process.json').exists())

    def test_launch_failure_does_not_prevent_later_jobs(self):
        with tempfile.TemporaryDirectory() as temp:
            r,calls,_=self.fake_suite(Path(temp),launch_error=True)
            self.assertEqual(r['status'],'incomplete');self.assertIn(('wp5',60),calls)
            self.assertIn('launch_error',r['jobs'][0]['attempts'][0])

    def test_similarity_failure_skips_wp5_only_and_reports_incomplete(self):
        with tempfile.TemporaryDirectory() as temp:
            r,calls,_=self.fake_suite(Path(temp),similarity_ok=False)
            self.assertEqual(r['status'],'incomplete');self.assertEqual(sum(j['status']=='skipped' for j in r['jobs']),60)
            self.assertIn(('wp4',21),calls);self.assertFalse(any(p=='wp5' for p,i in calls))

    def test_preflight_failure_admits_no_training_and_preserves_existing_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);old=root/'old.pt';old.write_bytes(b'preserve')
            with patch.object(o,'_invoke',return_value={'returncode':1,'timed_out':False}) as invoke,contextlib.redirect_stdout(io.StringIO()):r=o.run_suite(root/'new',min_free_gib=0)
            self.assertEqual(r['status'],'failed');self.assertEqual(invoke.call_count,1);self.assertEqual(r['jobs'],[]);self.assertEqual(old.read_bytes(),b'preserve')
            with self.assertRaises(FileExistsError):o.run_suite(root/'new',min_free_gib=0)

    def test_invalid_limits_do_not_create_session(self):
        with tempfile.TemporaryDirectory() as temp:
            for kw in ({'threads':0},{'max_attempts':4},{'job_timeout_seconds':0},{'min_free_gib':float('nan')},{'min_free_gib':float('inf')}):
                with self.assertRaises(ValueError):o.run_suite(Path(temp)/'new',**kw)
            self.assertFalse((Path(temp)/'new').exists())

    def test_incomplete_collector_never_creates_complete_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);o.write_json(root/'session_plan.json',o.build_plan())
            result=o.collect_phase(root,'wp4',[]);self.assertEqual(result['status'],'incomplete');self.assertEqual(len(result['missing_jobs']),21)
            self.assertFalse((root/'wp4_complete').exists())

    def full_wp4_fixture(self,root):
        raw=root/'raw';raw.mkdir();plan=write_suite(raw)
        unified={'wp4':plan,'jobs':[{'id':f'wp4_{i:03d}','phase':'wp4','index':i} for i in range(1,22)]}
        o.write_json(root/'session_plan.json',unified);successful=[]
        for i,run in enumerate(plan['runs'],1):
            stem=run['experiment_name']+f"_seed{run['seed']}";checkpoint=raw/(stem+'_final.pt');checkpoint.write_bytes(b'synthetic checkpoint - not a trained model')
            from wp123.metrics import read_matrix
            from wp4.data import file_hash
            tasks,matrix=read_matrix(raw/run['output_files'][0]);o.write_json(raw/(stem+'_reevaluation.json'),{'checkpoint_sha256':file_hash(checkpoint),'final_test_accuracy':dict(zip(tasks,matrix[-1]))})
            successful.append({'id':f'wp4_{i:03d}','phase':'wp4','index':i,'payload':str(raw)})
        return plan,successful

    def test_full_wp4_collection_validates_real_files_and_keeps_exact_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);plan,jobs=self.full_wp4_fixture(root);raw=root/'raw';before={p.name:p.read_bytes() for p in raw.iterdir()}
            result=o.collect_phase(root,'wp4',jobs);self.assertEqual(result['status'],'completed');target=root/'wp4_complete'
            for name,value in before.items():self.assertEqual((target/name).read_bytes(),value)
            self.assertEqual(before,{p.name:p.read_bytes() for p in raw.iterdir()})
            self.assertTrue((target/'verification.json').exists())
            with self.assertRaises(FileExistsError):o.collect_phase(root,'wp4',jobs)

    def test_collector_rejects_corrupt_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);plan,jobs=self.full_wp4_fixture(root);next((root/'raw').glob('*_final.pt')).write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'checkpoint hash'):o.collect_phase(root,'wp4',jobs)
            self.assertFalse((root/'wp4_complete/verification.json').exists())

    def test_collector_rejects_different_worker_environment(self):
        import shutil
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);plan,jobs=self.full_wp4_fixture(root);shutil.copytree(root/'raw',root/'different')
            (root/'different/environment.json').write_text('{"changed":true}')
            jobs[1]['payload']=str(root/'different')
            with self.assertRaisesRegex(ValueError,'environment/data differs'):o.collect_phase(root,'wp4',jobs)
            self.assertFalse((root/'wp4_complete/verification.json').exists())

    def test_full_wp5_collection_validates_sixty_runs_and_similarity_snapshot(self):
        import shutil
        from test_wp5_closing_report import write_closing_fixture
        from wp4.data import file_hash
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);raw,plan=write_closing_fixture(root);shutil.copytree(raw/'similarity',root/'similarity')
            jobs=[]
            for i,run in enumerate(plan['runs'],1):
                stem=run['experiment_name']+f"_seed{run['seed']}";cp=raw/(stem+'_final.pt');cp.write_bytes(b'synthetic checkpoint')
                path=raw/(stem+'_reevaluation.json');record=json.loads(path.read_text());record['checkpoint_sha256']=file_hash(cp);path.write_text(json.dumps(record))
                jobs.append({'id':f'wp5_{i:03d}','phase':'wp5','index':i,'payload':str(raw)})
            o.write_json(root/'session_plan.json',{'wp5':plan,'jobs':[{k:v for k,v in j.items() if k!='payload'} for j in jobs]})
            result=o.collect_phase(root,'wp5',jobs);self.assertEqual(result['status'],'completed')
            verified=json.loads((root/'wp5_complete/verification.json').read_text());self.assertEqual(len(verified['verified_runs']),60);self.assertTrue(verified['checkpoint_archive_complete'])
            self.assertEqual((raw/'similarity/similarity_manifest.json').read_bytes(),(root/'wp5_complete/similarity/similarity_manifest.json').read_bytes())

    def test_full_reference_collection_validates_twenty_seven_synthetic_records(self):
        from types import SimpleNamespace
        from wp4_comparison_fixtures import Tensor,Module
        from wp4.parameters import parameter_report
        from wp4.data import file_hash
        plan=o.build_plan();reference=plan['references']
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);raw=root/'raw';raw.mkdir();o.write_json(root/'session_plan.json',plan)
            o.write_json(raw/'plan.json',reference);o.write_json(raw/'environment.json',{'device':'cpu','synthetic':True})
            o.write_json(raw/'data_manifest.json',{'datasets':{t:{'split_counts':{'test':5}} for t in reference['config']['task_order']}})
            jobs=[]
            for i,identity in enumerate(reference['records'],1):
                heads={t:Module(n*3) for t,n in reference['config']['task_classes'].items()};adapters={t:Module(4) for t in heads} if identity['model_family']=='adapter' else {}
                backbone=Tensor(100);params=[('backbone',backbone),*[("head."+t,m.p) for t,m in heads.items()],*[("adapter."+t,m.p) for t,m in adapters.items()]]
                model=SimpleNamespace(heads=heads,adapters=adapters,named_parameters=lambda:iter(params),buffers=lambda:iter([]))
                cp=raw/(identity['name']+'.pt');cp.write_bytes(b'synthetic reference checkpoint')
                random=identity['kind']=='random_init';epochs=reference['config']['epochs_per_task']
                history=[] if random else [{'epoch':e,'optimizer_steps':1,'validation_loss':1/e,'validation_per_task':{t:{'loss':1/e,'accuracy':50} for t in identity['tasks']}} for e in range(1,epochs+1)]
                stop=None if random else {'restored_best_state':True,'criterion':'validation_loss','mode':'min','best_epoch':epochs,'best_validation_loss':1/epochs,'epochs_run':epochs,'patience':3,'min_delta':0,'stop_reason':'max_epochs'}
                o.write_json(raw/(identity['name']+'.json'),{'schema_version':1,'status':'completed','identity':identity,'config_sha256':reference['config_sha256'],'test_accuracy':{t:50 for t in identity['tasks']},'test_samples':{t:5 for t in identity['tasks']},'parameters':parameter_report(model,identity['tasks']),'history':history,'early_stopping':stop,'observation':{'measured_run_wall_seconds':1,'cuda_peak_allocated_bytes':None,'cuda_peak_reserved_bytes':None,'process_lifetime_peak_rss_bytes':None},'checkpoint_sha256':file_hash(cp),'environment_sha256':file_hash(raw/'environment.json'),'data_manifest_sha256':file_hash(raw/'data_manifest.json')})
                jobs.append({'id':f'references_{i:03d}','phase':'references','index':i,'payload':str(raw)})
            result=o.collect_phase(root,'references',jobs);self.assertEqual(result['status'],'completed')
            verified=json.loads((root/'references_complete/verification.json').read_text());self.assertEqual(len(verified['records']),27);self.assertTrue(verified['checkpoint_archive_complete'])

    def test_report_failure_keeps_independent_reports_running(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);phases={'references':{'status':'completed','directory':str(root/'refs')},'wp4':{'status':'completed','directory':str(root/'wp4')},'wp5':{'status':'incomplete'}}
            with patch('wp4.measurement_report.export',side_effect=ValueError('synthetic report error')),patch('wp4.comparison_plots.export_comparison') as resources,patch('wp123.orders.export') as curves:
                result=o.create_reports(root,phases)
            self.assertEqual(result['wp4_interpretation']['status'],'failed');self.assertEqual(result['wp4_resources']['status'],'completed')
            resources.assert_called_once();curves.assert_called_once()
