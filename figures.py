import io
"""Recreate figures from archived data on Windows with system fonts."""
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import numpy as np, csv,math,sys
D=Path(__file__).resolve().parent
root=D/'experiments'
def read(p):return list(csv.DictReader(open(p)))
for f,n in [('en','times'),('ko','malgun'),('b','malgunbd'),('s','arial'),('m','consola'),('t','timesbd'),('u','seguisym')]:
    pm.registerFont(TTFont(f,'C:/Windows/Fonts/'+n+'.ttf'))
ink='#14283D';mid='#506379';green='#006F68';red='#AE431F';blue='#245EAB';gray='#E5ECF0';white='#FFFFFF'
W,H=A4
L=48;R=W-L;A=R-L
def box(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def line(x,t,z,v,col=gray,l=.75):
    c.setStrokeColor(HexColor(col));c.setLineWidth(l);c.line(x,H-t,z,H-v)
def dot(x,y,col,r=2):
    c.setFillColor(HexColor(col));c.circle(x,H-y,r,fill=1,stroke=0)
def width(a,z,f):return pm.stringWidth(a,f,z)
def text(x,t,a,z=10,f='s',col=ink,align=0):
    x-=align*width(a,z,f)
    if x<L-4 or x+width(a,z,f)>R+4:print('wide',n,a[:35])
    c.setFillColor(HexColor(col));c.setFont(f,z);c.drawString(x,H-t,a)
    missing.update((f,ch) for ch in a if ord(ch) not in pm.getFont(f).face.charToGlyph)
def wrap(a,z,f,w=A):
    b=''
    for word in a.split():
        s=(b+' '+word).strip()
        if width(s,z,f)>w and b:yield b;b=word
        else:b=s
    if b:yield b
def para(a,z=None,f=None,col=ink,step=None):
    global y
    f=f or lang;z=z or (11.6 if lang=='en' else 10.6)
    for b in wrap(a,z,f):text(L,y,b,z,f,col);y+=step or 17
    y+=8
def table(a):
    global y
    for i,row in enumerate(a.split(';')):
        cols=row.split('|');w=A/len(cols)
        box(L,y-10,A,22,ink if not i else gray if i%2 else '#F7F9FA')
        for j,s in enumerate(cols):
            f='b' if not i or not j else 'ko'
            text(L+(j+.5)*w,y+4,s,min(9.1,(w-6)/max(width(s,1,f),.1)),f,white if not i else ink,.5)
        y+=22
    y+=13
def plot(key):
    global y
    curves=[]
    if key=='trace':
        for a,col in [('CBP',red),('HBP',green)]:
            d=np.load(root/f'E1_factorial/41011_{a}.npz')
            curves.append((a,col,list(enumerate(d['online'][:600],1))))
        ticks=[0,100,200,300,400,500,600];yt=[.1,1,10,100];ylabel='Online loss (log)';xlabel='Epoch';marks=np.nonzero(d['event'])[0]+1
    elif key=='example':
        for a,col in [('1',blue),('third',green),('0.1',red)]:
            curves.append(({'1':'Keep','third':'Retain 1/3','0.1':'Retain 10%'}[a],col,[(int(d['k']),float(d['frozen'])) for d in read(D/'example.csv') if d['arm']==a]))
        ticks=[199,230,260,290,320,350,360];yt=[.1,1,10,100];ylabel='Frozen loss (log)';xlabel='Epoch';marks=[]
    elif key=='dose':
        for k,col in [('59',blue),('199',green)]:
            curves.append(('Fork '+k,col,[(i,100*int(d['success'])/int(d['n'])) for i,d in enumerate(d for d in read(root/'summary.csv') if d['exp']=='E2' and d['k']==k)]))
        ticks=list(range(8));yt=[0,25,50,75,100];xlabel='Weight retained (%)';ylabel='Online hits (%)';marks=[]
    else:
        for a,col in [('BP',red),('Hop',green)]:
            vals=sorted(int(d['epochs']) for d in read(root/'E5_frozen/runs.csv') if d['arm']==a and int(d['success']))
            pts=[(1,0)]
            for i,v in enumerate(vals):pts.extend([(v,i),(v,i+1)])
            curves.append((a,col,pts+[(10000,len(vals))]))
        ticks=[1,10,100,1000,10000];yt=[0,25,50,75,100];xlabel='Epoch (log)';ylabel='Frozen hits (%)';marks=[]
    if key in ('eight','ten'):
        bits=8 if key=='eight' else 10
        curves=[]
        for a,col in zip('ABC',[red,blue,green]):
            rows=read(root/'E8_three'/f'{bits}test.csv')
            vals=sorted(int(d['epochs']) for d in rows if int(d['success']) and float(d['R'])==dict(A=.3,B=3,C=600)[a])
            pts=[(1,0)]
            for i,v in enumerate(vals):pts.extend([(v,i),(v,i+1)])
            curves.append((a+'  '+('HBP' if a=='C' else 'BP'),col,pts+[(30000,len(vals))]))
        ticks=[1,10,100,1000,10000,30000];yt=[0,25,50,75,100];xlabel='Epoch (log)';ylabel='Frozen hits (%)';marks=[]
    def draw():
        x0=L+32;x1=R-14;t=y+22;u=t+163
        X=lambda x:x0+(x1-x0)*(math.log10(x)/math.log10(ticks[-1]) if key in ('cdf','eight','ten') else (x-ticks[0])/(ticks[-1]-ticks[0]))
        Y=lambda v:u-(u-t)*((math.log10(max(.05,v))+1.30103)/3.30103 if yt[0] else v/100)
        text(L,y+1,ylabel,9,'b',mid)
        for i,(label,col,pts) in enumerate(curves):
            x=L+185+105*i;line(x,y-2,x+15,y-2,col,2);text(x+19,y,label,8.5,'b',col)
        for v in yt:
            line(x0,Y(v),x1,Y(v));text(x0-6,Y(v)+3,str(v),8,'s',mid,1)
        for i in ticks:
            label=['100','99','95','90','75','50','33.3','10'][i] if key=='dose' else str(i)
            text(X(i),u+13,label,8,'s',mid,.5)
        text((x0+x1)/2,u+29,xlabel,9,'s',mid,.5)
        for m in marks:line(X(m),t,X(m),u,'#C2CDD5',.65)
        for label,col,pts in curves:
            path=c.beginPath()
            for j,(i,v) in enumerate(pts):
                (path.lineTo if j else path.moveTo)(X(i),H-Y(v))
                if key=='dose':dot(X(i),Y(v),col,3)
            c.setLineWidth(1.35);c.setStrokeColor(HexColor(col));c.drawPath(path)
            dot(X(i),Y(v),col,2.2)
    draw()
    orig=c
    def save():
        global c
        c=Canvas(str(D/(key+'.pdf')),pagesize=(W,247))
        c.translate(0,247-H+y-20);draw();c.save();c=orig
    if lang=='en':save()
    y+=237
def illustration(key):
    global y
    k=lang=='ko'
    def label(x,v,en,kr,col=mid,size=9):
        text(L+x,y+v,kr if k else en,size,'b',col,.5)
    box(L,y-7,A,158,'#F2F6F8')
    if key=='wmm':
        points=[(12,28),(48,118),(80,86),(117,126),(155,77),(183,102),(238,22),(292,76),(325,59),(367,115),(408,68),(436,89),(484,19)]
        for v,col,t in [(50,blue,'b'),(108,green,'e')]:
            c.setDash(3,3);line(L+8,y+v,R-8,y+v,col);c.setDash()
        for (a,b),(d,e) in zip(points,points[1:]):
            line(L+a,y+b,L+d,y+e,ink,1.65)
            if max(b,e)>108:
                x=a+(d-a)*(108-b)/(e-b)
                lo,hi=sorted([x,a if b>108 else d])
                line(L+lo,y+108,L+hi,y+108,green,4)
        for a,b in points[1::2]:dot(L+a,y+b,green if b>108 else mid,3)
        label(111,20,'Coarse region A','넓은 영역 A',blue)
        label(365,20,'Coarse region B','넓은 영역 B',blue)
        label(113,44,'Barrier level','장벽 기준',blue,8)
        label(244,104,'Acceptance level','성공 기준',green,8)
        label(248,142,'Parameter path','파라미터 경로')
    elif key=='path':
        label(110,13,'One proportional contraction','한 번의 비례 축소',green)
        label(390,13,'Possible continuations','개입 이후 가능한 경로',blue)
        line(L+28,y+127,L+261,y+39,mid)
        line(L+261,y+39,L+144.5,y+83,green,3)
        for a,b in [(156,72),(161,84)]:line(L+a,y+b,L+144.5,y+83,green,2)
        for x,v,t in [(28,127,'0'),(261,39,'w'),(144.5,83,'0.5 w')]:
            dot(L+x,y+v,ink,3);label(x,v+16,t,t,ink)
        for x,v,dx,dy,col in [(261,39,115,20,mid),(144.5,83,232,41,blue)]:
            c.setStrokeColor(HexColor(col));c.setLineWidth(1.7)
            c.bezier(L+x,H-y-v,L+x+45,H-y-v+50,L+x+dx-35,H-y-v-dy-40,L+x+dx,H-y-v-dy)
            dot(L+x+dx,y+v+dy,col,3)
        label(432,61,'Continue BP','BP 계속',mid)
        label(436,126,'Resume BP','축소 후 BP',blue)
    else:
        label(245,13,'Paired outcomes per 100 seeds','시드 100쌍의 성공 여부',ink)
        for j,(name,vals) in enumerate([('8-bit',[89,8,3,0]),('10-bit',[64,26,8,2])]):
            label(28,48+43*j,name,name,ink);x=L+58
            for v,col in zip(vals,[blue,green,red,mid]):
                if v:
                    box(x,y+31+j*43,4.28*v,25,col)
                    text(x+2.14*v,y+47+j*43,str(v),8 if v>2 else 6,'b',white,.5)
                    x+=4.28*v
        for i,(a,b,col) in enumerate([('Both','모두 성공',blue),('HBP only','HBP만 성공',green),('BP only','BP만 성공',red),('Neither','모두 실패',mid)]):
            box(L+34+i*120,y+122,9,9,col);label(82+i*120,130,a,b,ink,8)
    y+=172


from shutil import copyfile
lang='en'
missing=set()
for n,key in enumerate(['trace','wmm','path','eight','ten','pairs','dose','example','trace','cdf'],1):
    target=D/('Figure_'+(str(n) if n<=8 else 'S'+str(n-8))+'.pdf')
    if key in ('wmm','path','pairs'):
        y=12
        c=Canvas(str(target),pagesize=(A+12,170))
        c.translate(-L+6,170-H)
        illustration(key)
        c.save()
    else:
        c=Canvas(io.BytesIO(),pagesize=A4)
        y=30
        plot(key)
        copyfile(D/(key+'.pdf'),target)
assert not missing
