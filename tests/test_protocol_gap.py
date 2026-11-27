"""CPU tests for the isolated protocol sensitivity experiment."""
import json
import random
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from experiments import run_protocol_gap as gap
from training.study_state import trusted_load


class PlanTests(unittest.TestCase):
    def test_twelve_unique_runs(self):
        args = SimpleNamespace(datasets=['wlasl100', 'msasl100'], seeds=[123, 456, 789], output='/new')
        runs = gap.build_runs(args)
        self.assertEqual(len(runs), 12)
        self.assertEqual(len({r['directory'] for r in runs}), 12)
        self.assertEqual(sum(r['condition'] == 'trainval' for r in runs), 6)

    def test_five_results_and_earliest_ties(self):
        history = [dict(epoch=1, val_acc=.8, test_acc=.6, test_loss=1.),
                   dict(epoch=2, val_acc=.7, test_acc=.9, test_loss=.7),
                   dict(epoch=3, val_acc=.8, test_acc=.9, test_loss=.6)]
        a = gap.select_results(history, 'train')
        b = gap.select_results(history, 'trainval')
        self.assertEqual(len(a) + len(b), 5)
        self.assertEqual(a['A_validation_best']['epoch'], 1)
        self.assertEqual(a['A_validation_best']['test_acc'], .6)
        self.assertEqual(a['A_final']['epoch'], 3)
        self.assertEqual(a['A_test_best_exploratory']['epoch'], 2)
        self.assertTrue(b['B_test_best_exploratory']['exploratory_test_selected'])
        self.assertFalse(b['B_final']['exploratory_test_selected'])
        with self.assertRaises(ValueError):
            gap.select_results(history[1:], 'train')

    def test_does_not_adopt_nonempty_study_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'best.pth.tar').touch()
            with self.assertRaises(ValueError):
                gap.check_output_directory(root)

    def test_metadata_without_walking_images_and_includes_exclusions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'traintestlist').mkdir()
            (root / 'traintestlist/trainlist01.txt').write_text('clip 0\n')
            (root / 'native_feeder_exclusions.json').write_text('[]')
            (root / 'frames').mkdir()
            (root / 'frames/fakelist.txt').write_text('not an annotation')
            hashes = gap.metadata_hashes({'msasl100': str(root)}, ['msasl100'])
            self.assertEqual(len(hashes), 2)
            self.assertNotIn(str(root / 'frames/fakelist.txt'), hashes)

    def test_export_has_thirty_scores_and_paired_differences(self):
        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(datasets=['wlasl100', 'msasl100'], seeds=[123, 456, 789], output=temp)
            runs = gap.build_runs(args)
            history = [dict(epoch=1, val_acc=.8, test_acc=.6, test_loss=1.)]
            for run in runs:
                folder = Path(run['directory'])
                folder.mkdir(parents=True)
                gap.write_json(folder / 'summary.json', {'results': gap.select_results(history, run['condition'])})
            rows = gap.export_results(Path(temp), runs)
            self.assertEqual(len(rows), 30)
            aggregate = json.loads((Path(temp) / 'aggregate.json').read_text())
            self.assertEqual(len(aggregate), 10)
            self.assertTrue(all(r['n'] == 3 and r['sample_std_percent'] == 0 for r in aggregate))
            self.assertEqual(len(json.loads((Path(temp) / 'paired_differences.json').read_text())), 24)


class TinyModel(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.encoder_q = torch.nn.Module()
        self.encoder_q.features = torch.nn.Linear(2, 2)
        self.encoder_q.proj = torch.nn.Module()
        self.encoder_q.proj.fc = torch.nn.Linear(2, 2)

    def cuda(self):
        return self

    def forward(self, x):
        return self.encoder_q.proj.fc(self.encoder_q.features(x))


class FakeBase(torch.utils.data.Dataset):
    def __init__(self, root, data_split, **kwargs):
        self.flag = 4
        n = 6 if data_split == 'train' else 2
        self.video_list = np.asarray(['{}/{}'.format(data_split, i) for i in range(n)])

    def __len__(self):
        return len(self.video_list)


class FakeAdapter(torch.utils.data.Dataset):
    def __init__(self, base, target, train, sampling):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        return torch.tensor([float(index), 1.]), index % 2


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.context = ExitStack()
        self.addCleanup(self.context.close)
        self.context.enter_context(patch.object(torch.cuda, 'is_available', return_value=True))
        self.context.enter_context(patch.object(torch.cuda, 'get_rng_state_all', return_value=[]))
        self.context.enter_context(patch.object(torch.cuda, 'set_rng_state_all'))
        self.context.enter_context(patch.object(torch.cuda, 'get_device_name', return_value='fake GPU'))
        self.context.enter_context(redirect_stdout(io.StringIO()))
        self.temp = self.context.enter_context(tempfile.TemporaryDirectory())
        self.root = Path(self.temp)
        self.pretrain = self.root / 'pretrain.pth'
        torch.save({'state_dict': TinyModel().state_dict()}, self.pretrain)
        self.spec = {'epochs': 3, 'workers': 0, 'pretrained': str(self.pretrain),
                     'roots': {'wlasl100': self.temp, 'msasl100': self.temp}}
        self.train_calls = 0
        self.fail_at = None
        self.module = SimpleNamespace(WLASL=FakeBase, MSASL=FakeBase,
            WLASLSupervised=FakeAdapter, MSASLSupervised=FakeAdapter, MASA=TinyModel,
            collate_supervised=torch.utils.data.default_collate,
            set_seed=self.seed, run_epoch=self.epoch)
        original_import = gap.importlib.import_module
        self.context.enter_context(patch.object(gap.importlib, 'import_module',
            side_effect=lambda name, *a, **k: self.module if name.startswith('training.')
                        and name.endswith('.finetune') else original_import(name, *a, **k)))

    @staticmethod
    def seed(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    def epoch(self, model, loader, criterion, optimizer, device, train):
        model.train(train)
        if train:
            self.train_calls += 1
            if self.train_calls == self.fail_at:
                raise RuntimeError('simulated interruption')
        total, correct, loss_total = 0, 0, 0.
        with torch.set_grad_enabled(train):
            for x, y in loader:
                # Exercise all three RNGs, including evaluation RNG consumption.
                x = x + torch.rand_like(x) + random.random() + np.random.rand()
                logits = model(x)
                loss = criterion(logits, y)
                if train:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                total += len(y)
                correct += int((logits.argmax(1) == y).sum())
                loss_total += float(loss.detach()) * len(y)
        return SimpleNamespace(acc=correct / total, loss=loss_total / total)

    def run_record(self, name, condition='train', dataset='wlasl100'):
        return dict(dataset=dataset, seed=123, condition=condition, directory=str(self.root / name))

    def test_audit_allows_classifier_but_detects_encoder_gap(self):
        model = TinyModel()
        state = model.state_dict()
        state.pop('encoder_q.proj.fc.weight')
        report = gap.audit_and_load(model, {'state_dict': {'module.' + k: v for k, v in state.items()}}, torch)
        self.assertEqual(report['missing_encoder_keys_except_classifier'], [])
        state.pop('encoder_q.features.weight')
        report = gap.audit_and_load(model, state, torch)
        self.assertEqual(report['missing_encoder_keys_except_classifier'], ['encoder_q.features.weight'])

    def test_evaluation_does_not_change_rng_even_on_failure(self):
        self.seed(123)
        expected = gap.capture_rng(torch, np)
        def fail():
            random.random(); np.random.rand(); torch.rand(3)
            raise RuntimeError('evaluation failed')
        with self.assertRaises(RuntimeError):
            gap.evaluate_without_rng_change(fail, torch, np)
        actual = gap.capture_rng(torch, np)
        self.assertEqual(expected['python'], actual['python'])
        np.testing.assert_array_equal(expected['numpy'][1], actual['numpy'][1])
        self.assertTrue(torch.equal(expected['torch'], actual['torch']))

    def test_resume_matches_uninterrupted_and_completed_run_skips(self):
        fresh = self.run_record('fresh')
        gap.run_worker(self.spec, fresh)
        interrupted = self.run_record('interrupted')
        self.train_calls = 0
        self.fail_at = 2
        with self.assertRaisesRegex(RuntimeError, 'simulated'):
            gap.run_worker(self.spec, interrupted)
        self.fail_at = None
        gap.run_worker(self.spec, interrupted)
        a = trusted_load(Path(fresh['directory']) / 'last.pth.tar')
        b = trusted_load(Path(interrupted['directory']) / 'last.pth.tar')
        self.assertEqual(a['history'], b['history'])
        for key in a['state_dict']:
            self.assertTrue(torch.equal(a['state_dict'][key], b['state_dict'][key]), key)
        before = self.train_calls
        gap.run_worker(self.spec, interrupted)
        self.assertEqual(before, self.train_calls)
        self.assertEqual(len(json.loads((Path(interrupted['directory']) / 'summary.json').read_text())['results']), 3)

    def test_b_uses_validation_for_training_and_never_evaluates_it(self):
        run = self.run_record('b', 'trainval', 'msasl100')
        gap.run_worker(self.spec, run)
        folder = Path(run['directory'])
        counts = json.loads((folder / 'split_counts.json').read_text())
        self.assertEqual(counts['training_used'], 6)
        self.assertFalse(counts['validation_selection_enabled'])
        history = json.loads((folder / 'metrics.json').read_text())
        self.assertTrue(all(r['val_acc'] is None for r in history))
        self.assertEqual(len(json.loads((folder / 'summary.json').read_text())['results']), 2)

    def test_wlasl_python_list_records_complete_training(self):
        class ListBase(FakeBase):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.video_list = [[record, '0'] for record in self.video_list.tolist()]

        self.module.WLASL = ListBase
        run = self.run_record('list_records')
        gap.run_worker(self.spec, run)
        folder = Path(run['directory'])
        splits = json.loads((folder / 'effective_splits.json').read_text())
        self.assertEqual(len(splits['non_test_records']), 6)
        self.assertEqual(splits['non_test_records'][0], ['train/0', '0'])
        self.assertEqual(len(splits['test_records']), 2)
        self.assertTrue((folder / 'summary.json').exists())


if __name__ == '__main__':
    unittest.main()
