"""Regenerate vector figures for final_report.tex with Python and ReportLab."""
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth

OUT = Path(__file__).parent / 'figures' / 'short'
OUT.mkdir(exist_ok=True)
ink, muted, light, blue, green, orange = '#172d46','#49617a','#d5e0ea','#226dcc','#007b69','#b34b1a'
gray='#b4c1ce'
def start(name,height):
    global c
    c=Canvas(str(OUT/(name+'.pdf')), pagesize=(390,height), invariant=1)
    c.setTitle(name.replace('_',' ').title())
    c.translate(0,height)
    c.scale(1,-1)
def t(x,y,s,size=9,col=ink,b=False,a='l'):
    c.saveState()
    c.setFillColor(HexColor(col))
    c.setFont('Helvetica-Bold' if b else 'Helvetica',size)
    c.scale(1,-1)
    {'l':c.drawString,'r':c.drawRightString,'m':c.drawCentredString}[a](x,-y,str(s))
    c.restoreState()
def line(x,y,u,v,color=light,w=1):
    c.setStrokeColor(HexColor(color)); c.setLineWidth(w); c.line(x,y,u,v)
def box(x,y,w,h,color):
    c.setFillColor(HexColor(color)); c.rect(x,y,w,h,fill=1,stroke=0)
def dot(x,y,color,r=3):
    c.setFillColor(HexColor(color)); c.circle(x,y,r,fill=1,stroke=0)
def tag(x,y,s,size=9,col=ink,b=False):
    # Text on a white patch, so gridlines do not run through it
    c.setFillColor(HexColor('#ffffff'))
    c.rect(x-2,y-size+.5,stringWidth(s,'Helvetica-Bold' if b else 'Helvetica',size)+4,size+2,fill=1,stroke=0)
    t(x,y,s,size,col,b)
def arrow(x,y,u):
    line(x,y,u,y,muted)
    for d in (-3,3):line(u-4,y+d,u,y,muted)
def card(x,y,w,title,sub,color=blue):
    box(x,y,w,31,'#eff5fa' if color==blue else '#e6f5f0')
    box(x,y,2,31,color)
    t(x+w/2,y+12,title,9,color,True,'m')
    t(x+w/2,y+24,sub,8.3,ink,False,'m')
def flow(name,steps):
    start(name,35)
    for i,(title,sub) in enumerate(steps):
        x=i*134
        card(x,2,122,title,sub,green if i==2 else blue)
        if i<2:arrow(x+123,17,x+133)
    c.save()
flow('deduction',[('Two clues','a + b = 1   and   a + b + c = 1'),('Subtract the equations','c = 0   (safe)'),('Revisit a third clue','c + d = 1   implies   d = 1')])
flow('search',[('Sample a layout','Match clues and mine count'),('Try up to four clicks','Branch on revealed clues'),('Select a move','Highest mean reward')])
flow('training',[('Generate a position','Helper or self-play'),('Predict on both passes','Visible clues only'),('Update after each pass','Compare with hidden mines')])
flow('value_training',[('31,075 expert games','Minimum-risk policy'),('406,751 positions','Label each by win or loss'),('Learn a value function','Predict the chance of a win')])

start('policy',83)
card(1,26,102,'Visible board','Clues and mine count')
arrow(104,41,119)
card(120,26,115,'HRM risk estimates','Any cell below 0.2%?')
for y,mark,title,sub in [(17,'Yes','Open as a batch','All cells below 0.2%'),(65,'No','Make a guess','One lowest-risk cell')]:
    line(235,41,247,41,muted);line(247,41,247,y,muted);arrow(247,y,277)
    t(252,y-4,mark,8,muted,True)
    card(278,y-15,111,title,sub,green)
c.save()

start('encoding',85)
# Two example cells, each with the 12 numbers the network receives for it
slots=[86+17*j for j in range(9)]
flags=[(257,'Covered?'),(309,'On board?'),(359,'Mine ratio')]
t(0,9,'Example cell',8.4,muted,True);t(slots[4]+8,9,'Clue showing (9 channels)',8.4,muted,True,'m')
for x,h in flags:t(x+8,9,h,8.4,muted,True,'m')
for j,x in enumerate(slots):t(x+8,23,j,8,muted,False,'m')
for y,clue,name in [(31,3,'Open'),(65,None,'Covered')]:
    c.setFillColor(HexColor('#ffffff' if clue else '#d5dde5'));c.setStrokeColor(HexColor('#8093a6'));c.setLineWidth(.8)
    c.rect(1,y,20,20,fill=1,stroke=1)
    if clue:t(11,y+14,clue,12,blue,True,'m')
    t(28,y+13.5,name,9,ink,True)
    arrow(68,y+10,81)
    for j,x in enumerate(slots):
        on=j==clue
        box(x,y+1,15,18,blue if on else '#e9eff5');t(x+8,y+13.5,int(on),9,'#ffffff' if on else muted,on,'m')
    for (x,_),v in zip(flags,[int(clue is None),1,'0.25']):
        on=v!=0
        box(x-4,y+1,24,18,green if on else '#e9eff5');t(x+8,y+13.5,v,9,'#ffffff' if on else muted,on,'m')
c.save()

start('comparisons',77)
for i,(name,sample,rate) in enumerate([('Selected HRM','Standard benchmark   /   1,500',31.5),('Same weights','Guessing study   /   4,000',35.4),('Six-hour HRM','Architecture study   /   1,500',22.2)]):
    y=24+i*20
    t(0,y+3,name,9,ink,True);t(89,y+3,sample,8.5,muted)
    box(226,y-4,rate*3.48,8,blue if i<2 else green);t(389,y+3,str(rate)+'%',9,ink,True,'r')
t(0,9,'Model',8,muted,True);t(89,9,'Experiment   /   expert games',8,muted,True);t(226,9,'Win rate',8,muted,True)
c.save()

start('calibration',92)
# 85 mines among 26,187 cells the HRM opened as safe (480 development games)
t(0,9,'Cells the HRM opened as safe (26,187 cells, 480 games)',9,ink,True)
for y,label,v,col,note in [(28,'Predicted mine rate',.049,blue,'about 1 in 2,000'),(48,'Cutoff for "safe"',.2,gray,''),
                            (68,'Actual mine rate',.325,orange,'about 1 in 300')]:
    t(0,y+3,label,8.8); w=v*470; s=f'{v:.3g}%'
    box(110,y-5,w,10,col); t(115+w,y+3,s,9,muted if col==gray else col,True)
    t(122+w+stringWidth(s,'Helvetica-Bold',9),y+3,note,8,muted)
t(110,88,'Actual risk was 6.6 times the prediction, and above the cutoff.',8.4,orange,True)
c.save()

def bars(name,rows,lo,hi,ticks,head,mid,scale=19):
    # Plain bars from zero. Each row keeps its 95% interval (l, h) only to decide the colour:
    # blue when the interval excludes zero, gray when the change is within noise.
    start(name,33+scale*len(rows))
    def at(v):return 170+190*(v-lo)/(hi-lo)
    t(0,9,head,8.5,muted,True);t(at(0) if lo<0 else 170,9,mid,8.5,muted,True,'m' if lo<0 else 'l')
    for v in ticks:
        line(at(v),15,at(v),15+len(rows)*scale,muted if v==0 else light,1 if v==0 else .6)
        t(at(v),26+len(rows)*scale,('+' if v>0 else '–' if v<0 else '')+str(abs(v)),8,muted,False,'m')
    for i,(label,l,v,h) in enumerate(rows):
        y=15+(i+.5)*scale
        color=blue if l>0 or h<0 else gray
        t(0,y+3,label,8.6)
        box(min(at(0),at(v)),y-4.5,abs(at(v)-at(0)),9,color)
        s=('+' if v>0 else '–' if v<0 else '')+f'{abs(v):g}'
        t(max(at(0),at(v))+4,y+3,s,8.4,blue if color==blue else muted,True)
    c.save()
bars('interventions',[
('Lower cutoff',-1.21,.42,2.07),
('Exhaust deductions',4.9,6,7.2),
('Exact risk for guesses',-1.3,0,1.3),
('12 simulations',-2.94,-.83,1.23),
('Longer reasoning',-2.6,.8,4.2)],-2,8,[-2,0,2,4,6,8],'Change','Win-rate change (pp)')
bars('varied',[
('All layouts',5.7,6.6,7.6),
('Rectangular',-1.7,-.2,1.5),
('Structured irregular',4.6,6.4,8.2),
('Irregular growth',11.3,13.5,15.9),
('Randomly carved',5.1,6.6,8.2)],-2,16,[0,4,8,12,16],'Board geometry','Gain from varied training (pp)',17)
bars('planning',[
('Add HRM features',-.8,.2,1.2),
('Two clicks vs. value',.2,1.2,2.1),
('Two clicks vs. edges',.93,1.72,2.51)],-1,3,[-1,0,1,2,3],'Comparison','Win-rate gain (pp)')
bars('guessing',[
('Fewest neighbors',1.55,2.42,3.28),
('Value from summaries',2.11,2.99,3.88),
('Two-click survival',3.27,4.14,5.01)],0,5,[0,1,2,3,4,5],'Strategy','Gain over random ties, 35.86% (pp)')

start('coverage',83)
t(0,9,'Strategies',8.4,muted,True);t(151,9,'Expert boards played',8.4,muted,True)
for i,(study,n) in enumerate([('HRM alone and outcome network',4000),('Value network with HRM features',8960),('Four full-sample strategies',16000)]):
    y=25+i*22
    t(0,y+3,study,8.7)
    box(151,y-4,193,8,'#edf2f6');box(151,y-4,193*n/16000,8,blue if i<2 else green)
    t(389,y+3,f'{n:,}',9,ink,True,'r')
c.save()

start('geometry',56)
for i,(a,b,title) in enumerate([(0,0,'Corner'),(1,0,'Edge'),(1,1,'Interior')]):
    x=i*131
    for u in range(3):
        for v in range(3):
            box(x+u*14,7+v*14,13,13,green if (u,v)==(a,b) else '#cbdff5' if max(abs(u-a),abs(v-b))==1 else '#f0f3f7')
    t(x+48,24,title,9,ink,True);t(x+48,38,['3 neighbors','5 neighbors','8 neighbors'][i],8.5,muted)
c.save()

start('deductions',69)
for i,(name,a,b,delta) in enumerate([('Win rate','30.7%','36.7%','+144 wins'),('HRM decisions','35,400','7,506','78.8% fewer'),('Time per game','153 ms','89 ms','64 ms faster')]):
    x=134*i
    t(x,10,name,9,ink,True)
    t(x,32,a,10,muted);arrow(x+41,28,x+58);t(x+65,32,b,10,green,True)
    line(x,40,x+114,40);t(x,55,delta,9,green,True)
c.save()

start('checkpoints',58)
t(0,9,'Extra training updates before testing',8.4,muted,True)
for i,(name,val,n,col) in enumerate([('Five rectangles',20000,'final weights',blue),('Varied boards',12000,'best validation',green)]):
    y=24+20*i
    t(0,y+3,name,9,ink,True);w=val*.0105
    box(110,y-4.5,w,9,col);t(115+w,y+3,f'{val:,}  ({n})',8.4,muted)
c.save()

start('architecture',114)
t(0,9,'Model',8.5,muted,True);t(124,9,'Computation',8.5,muted,True);t(245,9,'What changes',8.5,muted,True)
for i,(name,labels,note) in enumerate([('Feed-forward','1234','Distinct weights at each step'),('Propagation','PPPP','One block repeated 30 times'),('TRM','WWWA','Shared module for both states'),('HRM','LLH','Gradients through final L and H'),('Full-gradient HRM','LLH','Gradients through all three')]):
    y=24+20*i
    t(0,y+3,name,9,ink,True);t(245,y+3,note,8.4)
    for j,s in enumerate(labels):
        x=124+25*j
        color=[muted,blue,ink,green][j] if i==0 else green if s=='H' else blue
        box(x,y-7,19,14,color);t(x+9.5,y+3,s,8.5,'#ffffff',True,'m')
        if j:line(x-6,y,x,y,muted)
    if i>=3:line(124+(25 if i==3 else 0),y+9,193,y+9,orange,1.6)
c.save()

start('audit',100)
card(0,34,98,'121 guesses','3 unresolved')
for y,title,sub,out,detail in [(19,'Safe move exists','57 positions','46 selected it','11 took avoidable risk'),(80,'Guess required','61 positions','48 minimized risk','13 took higher risk')]:
    line(98,49,112,49,muted);line(112,49,112,y,muted);arrow(112,y,129)
    card(130,y-15,110,title,sub);arrow(241,y,262);card(263,y-15,126,out,detail,green)
c.save()

start('fatal',63)
x=0
for i,(name,n,col) in enumerate([('Minimum risk',139,green),('Safer alternative',106,blue),('Safe move missed',13,orange),('Unresolved',10,muted)]):
    w=390*n/268
    box(x,1,w-.8,14,col);x+=w
    u=i%2*198;y=31+i//2*20
    dot(u+4,y-3,col);t(u+14,y,name,9);t(u+177,y,n,9,ink,True,'r')
c.save()

start('gradient',69)
for i,name in enumerate(['Standard HRM','Full-gradient HRM']):
    y=23+28*i
    t(0,y+3,name,9,ink,True)
    for j,label in enumerate('LLHLLH'):
        x=115+j*45
        active=j>=4-i
        box(x,y-9,39,18,green if active else '#e6edf3')
        t(x+19.5,y+3,label,9,'#ffffff' if active else muted,True,'m')
        if j:line(x-6,y,x,y,muted)
t(115,8,'First cycle',8,muted,True);t(250,8,'Final cycle',8,muted,True)
c.save()

def pairs(name,rows,first,second,xmax,head='Expert win rate'):
    # Two bars per row: gray for the first condition, blue for the second, values printed at the ends
    start(name,24+26*len(rows))
    t(0,9,head,8.5,muted,True)
    box(170,3,7,7,gray);t(181,9,first,8.3,muted);x=181+stringWidth(first,'Helvetica',8.3)+12
    box(x,3,7,7,blue);t(x+11,9,second,8.3,muted)
    for i,(label,a,b) in enumerate(rows):
        y=22+26*i
        t(0,y+9,label,8.7)
        for dy,v,col in ((0,a,gray),(10,b,blue)):
            w=200*v/xmax
            box(170,y+dy,w,8,col);t(174+w,y+dy+7,f'{v}%',8,muted if col==gray else blue,col==blue)
    c.save()
pairs('repeat',[('HRM',22.2,18.1),('Full-gradient HRM',27.1,26.5),('TRM control',26.7,28.2),('Propagation',27.4,26.2),('Feed-forward, 8 blocks',21.2,22.4)],'First run','Repeat',30)

start('future',118)
for i,(question,change,test) in enumerate([('Distant clues','Convolution, attention or both','Equal time on both board sets'),('Learning to guess','Train on equally risky pairs','Unseen shapes without a solver'),('Training duration','Extend varied training','Track held-out validation wins')]):
    y=19+i*34
    box(0,y,91,25,'#e9f2fb');t(5,y+16,question,8.7,blue,True)
    t(100,y+16,change,8.5)
    arrow(226,y+13,241);t(248,y+16,test,8.5,green,True)
for x,h in [(0,'Open question'),(100,'Proposed experiment'),(248,'Evaluation')]:t(x,10,h,9,muted,True)
c.save()

pairs('passes',[('0.20% cutoff',24.4,22.8),('0.05% cutoff',26.3,24.2)],'2 passes','4 passes',30)

start('search_cost',133)
t(0,9,'Policy',8.5,muted,True);t(140,9,'Win rate',8.5,muted,True);t(275,9,'Time per game',8.5,muted,True)
y=26
for head,rows in [('Budget pilot   /   96 games',[('HRM',27.1,119),('MCTS (12)',29.2,169),('MCTS (40)',28.1,247)]),
                  ('After clue deduction   /   240 games',[('Deduction',30.0,216),('Deduction + MCTS (12)',29.2,239)])]:
    t(0,y+3,head,8.5,ink,True);y+=16
    for name,rate,ms in rows:
        color=green if 'MCTS' in name else muted
        t(0,y+3,name,8.7)
        box(140,y-4,rate*2.9,8,color);t(145+rate*2.9,y+3,f'{rate:.1f}%',8.7,ink,True)
        box(275,y-4,ms*.31,8,color);t(280+ms*.31,y+3,f'{ms} ms',8.7,ink,True)
        y+=15
    y+=5
c.save()
