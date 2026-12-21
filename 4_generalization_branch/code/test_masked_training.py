import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

import agent_code  # noqa: F401  (puts the main agent code on sys.path)
from minesweeper_rm import HRM,TRM,encode,policy_clicks,frontier
from masked_minesweeper import pack,masked_loss,Pool
from random_boards.generator import explicit_configuration
from random_boards.acceptance import reference
from random_boards.protocol import TrainingSampler,verify_seal
from train_masked import play_records

ROOT=Path(__file__).resolve().parents[1]
RELEASE=ROOT/"results/08_generalization_v1"


class MaskedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def fixture(self):
        mask=set(range(35))-{9,10,16,17}
        c=explicit_configuration(7,5,5,mask,"fixture")
        g=dict(id="game",config_id="fixture",mines=[1,4,12,25,34],solver_seed=1)
        return c,g

    def test_torch_clues_flood_encoding_and_action_mask(self):
        c,g=self.fixture()
        board=pack([(c,g)],height=9,width=11)
        counts,bits,status=reference(c,g)
        for i in c["mask"]:
            y,x=divmod(i,c["width"])
            if i not in g["mines"]:
                self.assertEqual(int(board["counts"][0,y,x]),counts[i])
            self.assertEqual(bool(board["rev"][0,y,x]),bits[i]=="1")
        x=encode(board["rev"],board["counts"],board["totals"],board["mask"])
        self.assertTrue(torch.equal(x[0,10].bool(),board["mask"][0]))
        self.assertEqual(float(x.masked_select(~board["mask"][:,None].expand_as(x)).abs().sum()),0)
        # An attractive prediction outside the shape must never be clicked.
        pm=torch.ones_like(board["counts"],dtype=torch.float32)
        pm[~board["mask"]]=-100
        clicks=policy_clicks(pm,board["rev"],.002,board["mask"])
        self.assertEqual(int(clicks.sum()),1)
        self.assertFalse(bool((clicks & (~board["mask"]|board["rev"])).any()))
        changed=board["counts"].clone(); changed[~board["rev"]]=8
        self.assertTrue(torch.equal(x,encode(board["rev"],changed,board["totals"],board["mask"])))

    def test_loss_ignores_missing_revealed_and_padding(self):
        c,g=self.fixture(); board=pack([(c,g)],height=8,width=9)
        a=torch.randn_like(board["counts"],dtype=torch.float32,requires_grad=True)
        loss=masked_loss(a,board); loss.backward()
        invalid=~board["mask"]|board["rev"]
        self.assertEqual(float(a.grad[invalid].abs().sum()),0.)
        self.assertGreater(float(a.grad[~invalid].abs().sum()),0.)

    def test_both_architectures_are_padding_invariant_and_trainable(self):
        c,g=self.fixture()
        for cls in (HRM,TRM):
            torch.manual_seed(19)
            model=cls(d=8,blocks=1)
            # Nonzero residual branches ensure this tests masked convolutions,
            # not only the zero-initialized residual identity path.
            for name,param in model.named_parameters():
                if name.endswith('c2.weight'):
                    torch.nn.init.normal_(param,std=.02)
            a=pack([(c,g)]); b=pack([(c,g)],height=9,width=11)
            outputs=[]
            for board in (a,b):
                mask=board["mask"][:,None]
                state=model.init_state(1,*board["mask"].shape[1:],mask)
                for _ in range(2):
                    state,logits=model.segment(state,encode(board["rev"],board["counts"],board["totals"],board["mask"]),mask)
                outputs.append(logits)
                self.assertTrue(all(float(z.detach().masked_select(~mask.expand_as(z)).abs().sum())==0 for z in state))
            torch.testing.assert_close(outputs[0],outputs[1][:,:5,:7],atol=2e-5,rtol=2e-5)
            masked_loss(outputs[0],a).backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_manifest_play_never_selects_invalid_cell(self):
        c,g=self.fixture()
        for cls in (HRM,TRM):
            rows=play_records(cls(d=8,blocks=1),{c["id"]:c},[g],"cpu",segments=1,batch_size=1)
            self.assertEqual(rows[0]["invalid_actions"],0)
            self.assertIn(rows[0]["status"],("win","mine_loss"))

    def test_legacy_rectangular_calls_remain_supported(self):
        c=explicit_configuration(8,8,10)
        g=dict(mines=random.Random(8).sample(list(range(1,64)),10))
        b=pack([(c,g)])
        torch.testing.assert_close(encode(b["rev"],b["counts"],10),encode(b["rev"],b["counts"],b["totals"],b["mask"]))
        for cls in (HRM,TRM):
            model=cls(d=8,blocks=1)
            state=model.init_state(1,8,8)
            x=encode(b["rev"],b["counts"],10)
            _,a=model.segment(state,x)
            _,bb=model.segment(state,x,b["mask"][:,None])
            torch.testing.assert_close(a,bb,atol=2e-5,rtol=2e-5)

    def test_training_resume_is_exact_and_heldout_is_guarded(self):
        verify_seal(RELEASE)
        with tempfile.TemporaryDirectory() as temp:
            base=[sys.executable,str(ROOT/"code/train_masked.py"),"train","--release",str(RELEASE),
                  "--d","8","--blocks","1","--batch-size","1","--updates","4","--segments","2",
                  "--validation-games","2","--validate-every","4","--save-every","2","--threads","1","--device","cpu"]
            paths=[Path(temp)/name for name in ("full","resume","trm")]
            subprocess.run(base+["--out",str(paths[0])],check=True,capture_output=True,text=True)
            subprocess.run(base+["--out",str(paths[1]),"--stop-after","2"],check=True,capture_output=True,text=True)
            subprocess.run(base+["--out",str(paths[1]),"--resume"],check=True,capture_output=True,text=True)
            a=torch.load(paths[0]/"latest.pt",weights_only=True)
            b=torch.load(paths[1]/"latest.pt",weights_only=True)
            for key in ("model","ema"):
                for name in a[key]:
                    torch.testing.assert_close(a[key][name],b[key][name],rtol=0,atol=0)
            self.assertEqual(a["sampler"],b["sampler"])
            torch.testing.assert_close(a["torch_rng"],b["torch_rng"],rtol=0,atol=0)
            subprocess.run(base+["--out",str(paths[2]),"--arch","trm"],check=True,capture_output=True,text=True)
            blocked=subprocess.run([sys.executable,str(ROOT/"code/train_masked.py"),"eval","--release",str(RELEASE),
                                    "--ckpt",str(paths[0]/"best.pt"),"--split","test","--out",str(Path(temp)/"test")],capture_output=True,text=True)
            self.assertNotEqual(blocked.returncode,0)
            self.assertIn("requires --registration",blocked.stderr)
            subprocess.run([sys.executable,str(ROOT/"code/train_masked.py"),"eval","--release",str(RELEASE),
                            "--ckpt",str(paths[0]/"best.pt"),"--split","validation","--games","2","--device","cpu",
                            "--out",str(Path(temp)/"validation")],check=True,capture_output=True,text=True)
            registration=Path(temp)/"registration.json"
            subprocess.run([sys.executable,str(ROOT/"code/train_masked.py"),"register","--release",str(RELEASE),
                            "--ckpt",str(paths[0]/"best.pt"),"--device","cpu","--segments","1",
                            "--out",str(registration)],check=True,capture_output=True,text=True)
            mismatch=subprocess.run([sys.executable,str(ROOT/"code/train_masked.py"),"eval","--release",str(RELEASE),
                            "--ckpt",str(paths[0]/"best.pt"),"--split","test","--device","cpu",
                            "--registration",str(registration),"--out",str(Path(temp)/"mismatch")],capture_output=True,text=True)
            self.assertNotEqual(mismatch.returncode,0)
            self.assertIn("registration mismatch: segments",mismatch.stderr)


if __name__=="__main__":
    unittest.main()
