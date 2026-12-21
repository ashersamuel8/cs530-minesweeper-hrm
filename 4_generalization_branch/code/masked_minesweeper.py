"""Masked-board batches shared by HRM/TRM training and manifest evaluation."""
import torch
import torch.nn.functional as F

import agent_code  # noqa: F401  (puts the main agent code on sys.path)
from minesweeper_rm import encode, first_click, flood, frontier, policy_clicks


def pack(records, device="cpu", height=None, width=None):
    """Pack (configuration, game) pairs without treating padding as cells."""
    height = height or max(c["height"] for c,g in records)
    width = width or max(c["width"] for c,g in records)
    if any(c["width"] > width or c["height"] > height for c,g in records):
        raise ValueError("board does not fit padded dimensions")
    mask = torch.zeros(len(records),height,width,dtype=torch.bool,device=device)
    mines = torch.zeros_like(mask)
    openings, totals = [], []
    for b,(c,g) in enumerate(records):
        for indices,target in ((c["mask"],mask),(g["mines"],mines)):
            idx = torch.tensor(indices,device=device,dtype=torch.long)
            target[b,idx//c["width"],idx%c["width"]] = True
        openings.append(c["opening"]//c["width"]*width+c["opening"]%c["width"])
        totals.append(c["mine_count"])
    counts = (F.conv2d(mines[:,None].float(),torch.ones(1,1,3,3,device=device),padding=1)
              .squeeze(1)-mines.float()).round().long()
    totals = torch.tensor(totals,device=device)
    rev = first_click(mines,counts,mask,torch.tensor(openings,device=device))
    return dict(mask=mask,mines=mines,counts=counts,totals=totals,rev=rev)


def won(board):
    return ~(board["mask"] & ~board["mines"] & ~board["rev"]).flatten(1).any(1)


def masked_loss(logits, board):
    valid = board["mask"] & ~board["rev"]
    weights = valid.float()*(.25+.75*frontier(board["rev"],board["mask"]).float())
    loss = F.binary_cross_entropy_with_logits(logits.float(),board["mines"].float(),reduction="none")
    return (loss*weights).sum()/weights.sum().clamp(min=1)


class Pool:
    """Sampler-backed games with a fixed 40×40 training canvas and carried state."""
    def __init__(self,sampler,model,batch_size,device,p_agent=0.,max_moves=64):
        self.sampler,self.model,self.device = sampler,model,device
        self.batch_size,self.p_agent,self.max_moves = batch_size,p_agent,max_moves
        self.records = [sampler.sample() for _ in range(batch_size)]
        self.board = pack(self.records,device,40,40)
        self.state = model.init_state(batch_size,40,40,self.board["mask"][:,None])
        self.age = torch.zeros(batch_size,device=device,dtype=torch.long)
        self.agent = torch.rand(batch_size,device=device)<p_agent
        self.pm = None

    @torch.no_grad()
    def reset(self,indices):
        if not len(indices):
            return
        records = [self.sampler.sample() for _ in indices]
        fresh = pack(records,self.device,40,40)
        for index,record in zip(indices.tolist(),records):
            self.records[index] = record
        for key,value in fresh.items():
            self.board[key][indices] = value
        state = self.model.init_state(len(indices),40,40,fresh["mask"][:,None])
        for i in range(2):
            self.state[i][indices] = state[i].to(self.state[i].dtype)
        self.age[indices] = 0
        self.agent[indices] = torch.rand(len(indices),device=self.device)<self.p_agent

    @torch.no_grad()
    def advance(self,threshold):
        b = self.board
        valid = b["mask"] & ~b["rev"]
        safe = valid & ~b["mines"]
        front = frontier(b["rev"],b["mask"]) & safe
        use_front = (torch.rand(self.batch_size,device=self.device)<.85) & front.flatten(1).any(1)
        candidates = torch.where(use_front[:,None,None],front,safe)
        scores = torch.rand(candidates.shape,device=self.device).masked_fill(~candidates,-1)
        clicks = torch.zeros_like(valid)
        clicks.flatten(1).scatter_(1,scores.flatten(1).argmax(1)[:,None],True)
        clicks &= candidates
        if self.pm is not None:
            agent_clicks = policy_clicks(self.pm,b["rev"],threshold,b["mask"])
            clicks = torch.where(self.agent[:,None,None],agent_clicks,clicks)
        else:
            clicks &= ~self.agent[:,None,None]
        lost = (clicks & b["mines"]).flatten(1).any(1)
        b["rev"] = flood(b["rev"] | (clicks & ~b["mines"]),b["mines"],b["counts"],b["mask"])
        self.age += 1
        done = won(b) | lost | (self.age>=self.max_moves)
        self.reset(done.nonzero().flatten())

    def state_dict(self):
        return dict(records=self.records,board={k:v.cpu() for k,v in self.board.items()},
                    state=[v.detach().cpu() for v in self.state],age=self.age.cpu(),agent=self.agent.cpu(),
                    pm=None if self.pm is None else self.pm.cpu())

    def load_state_dict(self,state):
        self.records = state["records"]
        self.board = {k:v.to(self.device) for k,v in state["board"].items()}
        self.state = [v.to(self.device) for v in state["state"]]
        self.age,self.agent = state["age"].to(self.device),state["agent"].to(self.device)
        self.pm = None if state["pm"] is None else state["pm"].to(self.device)

    def observations(self):
        return encode(self.board["rev"],self.board["counts"],self.board["totals"],self.board["mask"])
