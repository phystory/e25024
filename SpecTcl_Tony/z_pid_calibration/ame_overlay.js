// AME reference geometry is produced once by ame_z.py for both HTML views and the PNGs.
function clipAmeSegment(segment, box) {
  const [x,y,u,v] = segment;
  let begin=0, end=1;
  for (const [a,b,lo,hi] of [[x,u,box[0],box[1]], [y,v,box[2],box[3]]]) {
    if (a===b) { if (a<lo || a>hi) return null; continue; }
    const f=(lo-a)/(b-a), g=(hi-a)/(b-a);
    begin=Math.max(begin,Math.min(f,g)); end=Math.min(end,Math.max(f,g));
    if (begin>end) return null;
  }
  return [x+(u-x)*begin,y+(v-y)*begin,x+(u-x)*end,y+(v-y)*end];
}

class AmeOverlay {
  constructor(data, change, fit=null) {
    this.data=data; this.change=change; this.fit=fit;
    this.rows=data.rows.map(([z,a,symbol,mass,uncertainty,estimated],i)=>({z,a,symbol,mass,uncertainty,estimated,i,name:a+symbol}));
    this.byName=new Map(this.rows.map(row=>[row.name.toLowerCase(),row]));
    this.byA=new Map();
    for(const row of this.rows) {
      if(!this.byA.has(row.a)) this.byA.set(row.a,[]);
      this.byA.get(row.a).push(row);
    }
    for(const rows of this.byA.values()) rows.sort((a,b)=>a.z-b.z);
    this.maxA=Math.max(...this.byA.keys());
    this.edges={};
    for(const [scale,models] of Object.entries(data.models)){
      this.edges[scale]=models.map(m=>new Map(m.limit.map(([i,mid])=>[this.rows[i].z,{row:this.rows[i],mid}])));
    }
    this.node=id=>document.getElementById('ame-'+id);
    this.node('a').max=this.maxA;
    this.node('source').href=data.source;
    this.node('fit').hidden=!fit;
    this.unavailable=''; this.activeRow=null; this.picked=''; this.pointKey=null;
    for(const id of ['mode','ion','scale']) this.node(id).addEventListener('change',()=>this.update());
    this.node('a').addEventListener('input',()=>this.update());
    this.node('fit').onclick=()=>fit?.(this.visibleExtent());
    this.node('point').onchange=()=>{
      this.activeRow=null; this.lookupMessage=''; this.picked=this.node('point').value; this.change();
    };
    this.node('lookup').onsubmit=e=>{e.preventDefault();this.lookup(this.node('atom').value);};
    this.node('peaks').ontoggle=()=>{if(this.node('peaks').open)this.change();};
    this.node('peak-pick').onchange=()=>this.showPeakCount();
    this.node('open-peak').onclick=()=>{const item=this.peakItems?.get(this.node('peak-pick').value);if(item)this.openPeak?.(item.peak.id);};
    this.configure();
  }

  configure() {
    this.mode=this.node('mode').value; this.scale=this.node('scale').value;
    this.massA=this.node('a').valueAsNumber;
    this.states=this.node('ion').value==='all'?[0,1,2]:[Number(this.node('ion').value)];
    this.limit=this.mode==='limit'||this.mode==='both';
    this.isobar=this.mode==='isobar'||this.mode==='both';
    this.validA=Number.isInteger(this.massA)&&this.massA>=1&&this.massA<=this.maxA;
    this.node('a-wrap').hidden=!this.isobar;
    this.node('a').setAttribute('aria-invalid',String(this.isobar&&!this.validA));
    this.lines=[];
    for(const state of this.states) {
      const model=this.data.models[this.scale][state];
      if(this.limit) {
        const points=model.limit.map(([i,x])=>this.point(this.rows[i],x,state,'limit'));
        this.lines.push({kind:'limit',state,points,solid:model.segments,dashed:[]});
      }
      if(this.isobar&&this.validA) {
        const points=[], solid=[], dashed=[];
        for(const row of this.byA.get(this.massA)||[]) {
          const x=model.x[row.i]; if(x===null)continue;
          const pt=this.point(row,x,state,'isobar'), last=points.at(-1);
          if(last && row.z===last.row.z+1) {
            const segments=(row.estimated||last.row.estimated)?dashed:solid;
            segments.push([last.x,last.row.z,x,row.z]);
          }
          points.push(pt);
        }
        this.lines.push({kind:'isobar',state,points,solid,dashed});
      }
    }
    const key=this.node('key'); key.replaceChildren();
    if(this.mode==='off')return;
    for(const n of this.states) {
      const chip=document.createElement('span'); chip.className='ame-swatch';
      chip.style.color=this.data.colors[n]; chip.textContent=this.data.states[n]; key.append(chip);
    }
    if(this.limit) key.append(document.createTextNode('Step · neutron-rich measured-mass limit'));
    if(this.isobar&&this.validA) key.append(document.createTextNode('A = '+this.massA+' isobar · ◆ experimental · ◇ estimated (#), dashed segments'));
  }

  update() { this.pointKey=null; this.picked=''; this.configure(); this.change(); }

  point(row,x,state,kind) {
    return {row,x,state,kind,key:[kind,state,row.i].join('/')};
  }

  rowFor(name) {
    const text=String(name).normalize('NFKC').trim().toLowerCase().replace(/[\s^−-]/g,'');
    const m=/^(\d+)([a-z]+)(?:\d+\+)?$/.exec(text), r=/^([a-z]+)(\d+)$/.exec(text);
    return this.byName.get(m?m[1]+m[2]:r?r[2]+r[1]:text);
  }

  massText(row) {
    return row.name+' · '+(row.estimated?'trend-estimated (#)':'experimentally based')+
      ' · neutral-atom mass '+row.mass+' ± '+row.uncertainty+' u';
  }

  lookup(text, focus=true) {
    const row=this.rowFor(text);
    this.activeRow=row||null; this.picked=''; this.node('inspector').open=true;
    this.node('atom').value=text; this.lookupMessage=row?'':'No entry in AME2026 for “'+text+'”.';
    if(row&&focus&&this.fit&&!this.unavailable) {
      const points=this.lookupPoints().filter(p=>p.x>=this.axes[0] && p.x<=this.axes[1]
                            && p.row.z>=this.axes[2] && p.row.z<=this.axes[3]);
      if(points.length) {
        const xs=points.map(p=>p.x);
        this.fit([Math.min(...xs)-.02,Math.max(...xs)+.02,row.z-1.8,row.z+1.8]);
      }
    }
    this.change(); return row;
  }

  lookupPoints() {
    if(!this.activeRow)return [];
    const row=this.activeRow;
    return this.states.flatMap(n=>{
      const x=this.data.models[this.scale][n].x[row.i];
      return x===null?[]:[this.point(row,x,n,'lookup')];
    });
  }

  describePoint(p) {
    const r=p.row, state=this.data.states[p.state]+' · q = '+(r.z-p.state);
    if(p.kind==='limit')return r.name+' / '+(r.a+1)+r.symbol+' boundary · '+state+
      ' · midpoint A/q '+p.x.toFixed(5)+' at Z = '+r.z+' · last experimental mass: '+r.mass+' ± '+r.uncertainty+' u';
    return this.massText(r)+' · '+state+' · plotted A/q '+p.x.toFixed(5)+', Z = '+r.z;
  }

  sideAt(x,z,state) {
    const edges=this.edges[this.scale][state], row=edges.get(Math.round(z));
    const low=edges.get(Math.floor(z)),high=edges.get(Math.ceil(z));
    if(!row||!low||!high)return {side:'outside'};
    const delta=x-row.mid, halfX=.000625/2;
    const nearStep=Math.abs(z-Math.floor(z)-.5)<=(this.zBin||.035)/2 &&
      x>=Math.min(low.mid,high.mid)-halfX && x<=Math.max(low.mid,high.mid)+halfX;
    return {side:nearStep||Math.abs(delta)<=halfX?'near':delta>0?'right':'left',delta,row:row.row};
  }

  describePeak(x,z) {
    return this.states.map(n=>{
      const {side,delta,row}=this.sideAt(x,z,n),name=this.data.states[n];
      if(side==='outside')return name+' · outside the projected boundary range.';
      const where=side==='near'?'within half a bin of':side+' of';
      return name+' · '+where+' the boundary · Z = '+row.z+' row, last experimental mass '+row.name+
        ' · Δ(A/q) '+(delta>=0?'+':'')+delta.toFixed(5)+'.';
    });
  }

  countPeaks(boxes) {
    const peaks=this.getPeaks?.()||[], items=new Map(), table=this.node('counts');
    table.replaceChildren();
    for(let n=0;n<3;n++){
      const totals={right:0,near:0,left:0,outside:0};
      for(const peak of peaks){
        if(!peak.count||!boxes.some(b=>AmeOverlay.inside(peak.a,peak.z,b)))continue;
        const {side}=this.sideAt(peak.a,peak.z,n);totals[side]++;
        if(side==='right'&&this.states.includes(n))items.set(n+'/'+peak.id,{peak,state:n});
      }
      const row=table.insertRow();
      for(const v of [this.data.states[n],totals.right,totals.near,totals.left,totals.outside])row.insertCell().textContent=v;
    }
    this.peakItems=items;
    const key=[...items.keys()].join(';'),picker=this.node('peak-pick');
    if(this.peakKey!==key){
      const previous=picker.value;this.peakKey=key;picker.replaceChildren();
      for(const [id,{peak,state}] of items)picker.add(new Option(peak.id+' · '+this.data.states[state],id));
      if(items.has(previous))picker.value=previous;
    }
    picker.disabled=!items.size;this.node('open-peak').disabled=!items.size;this.showPeakCount();
  }

  showPeakCount() {
    const item=this.peakItems?.get(this.node('peak-pick').value);
    let text='No right-side peak in view for the selected ion hypothesis.';
    if(item){
      const {peak,state}=item;
      const ions=[...new Set((peak.ions||[]).filter(i=>i.state===state).map(i=>i.ion))];
      text=peak.id+' · A/q '+peak.a.toFixed(5)+', Z '+peak.z.toFixed(3)+' · '+peak.count.toLocaleString('en-US')+
        ' core-window counts · '+(ions.join(' / ')||'Unassigned for this charge state');
    }
    this.node('peak-count').textContent=text;
  }

  static inside(x,z,box) {return x>=box[0]&&x<=box[1]&&z>=box[2]&&z<=box[3];}

  visibleExtent() {
    if(this.unavailable||!this.axes)return null;
    const b=this.axes,xs=[],ys=[];
    for(const l of this.lines) {
      for(const p of l.points) if(AmeOverlay.inside(p.x,p.row.z,b)){xs.push(p.x);ys.push(p.row.z);}
      for(const seg of [...l.solid,...l.dashed]) {
        const hit=clipAmeSegment(seg,b); if(hit){xs.push(hit[0],hit[2]);ys.push(hit[1],hit[3]);}
      }
    }
    if(!xs.length)return null;
    const lo=Math.min(...xs),hi=Math.max(...xs),bottom=Math.min(...ys),top=Math.max(...ys);
    const dx=Math.max(.006,(hi-lo)*.04), dz=Math.max(.5,(top-bottom)*.04);
    return [lo-dx,hi+dx,bottom-dz,top+dz];
  }

  // All boxes passed into the overlay are in calibrated nuclear Z.
  refresh(boxes,axes,reason='') {
    this.axes=axes; this.unavailable=reason;
    this.node('key').hidden=!!reason;
    this.node('peaks').hidden=!!reason;
    if(!reason&&this.node('peaks').open)this.countPeaks(boxes);
    const messages=[];
    const choices=[];
    if(reason)messages.push(reason);
    else {
      if(this.isobar&&!this.validA)messages.push('Enter an integer A from 1 to '+this.maxA+'.');
      for(const line of this.lines) {
        const pts=line.points.filter(p=>boxes.some(b=>AmeOverlay.inside(p.x,p.row.z,b)));
        choices.push(...pts);
        if(!pts.length) {
          const crosses=[...line.solid,...line.dashed].some(s=>boxes.some(b=>clipAmeSegment(s,b)));
          if(!crosses)messages.push(this.data.states[line.state]+' '+(line.kind==='limit'?'limit':'A = '+this.massA)+
             (line.points.length?' is outside this view.':' has no coverage on this coordinate scale.'));
        }
      }
    }
    this.node('message').textContent=messages.join(' ');
    const choiceKey=choices.map(p=>p.key).join(';');
    const picker=this.node('point');
    if(choiceKey!==this.pointKey) {
      this.pointKey=choiceKey; picker.replaceChildren(); picker.disabled=!choices.length;
      for(const p of choices) {
        const text=(p.kind==='limit'?'Limit · ':'Isobar · ')+p.row.name+(p.row.estimated?' (#)':'')+' · '+this.data.states[p.state];
        picker.add(new Option(text,p.key));
      }
    }
    const selected=choices.find(p=>p.key===this.picked)||choices.find(p=>p.kind==='isobar'&&p.row.name==='135Xe')||choices[0];
    if(selected)picker.value=selected.key;
    this.selected=selected;
    if(this.fit)this.node('fit').disabled=!this.visibleExtent();
    let readout=this.lookupMessage||(selected?this.describePoint(selected):'');
    if(this.activeRow) {
      const ps=this.lookupPoints(); const projections=ps.map(p=>this.data.states[p.state]+' A/q '+p.x.toFixed(5)+', Z = '+p.row.z);
      readout=this.massText(this.activeRow)+(projections.length?' · '+projections.join(' / '):' · outside the selected calibration range.');
      if(!reason&&ps.length&&!ps.some(p=>boxes.some(b=>AmeOverlay.inside(p.x,p.row.z,b))))readout+=' Outside this view.';
    }
    this.node('readout').textContent=readout;
  }

  draw(ctx,rect,box,unit=1) {
    if(this.unavailable||this.mode==='off')return;
    const [l,t,w,h]=rect;
    const px=x=>l+(x-box[0])/(box[1]-box[0])*w, py=z=>t+(box[3]-z)/(box[3]-box[2])*h;
    ctx.save();ctx.beginPath();ctx.rect(l,t,w,h);ctx.clip();ctx.lineJoin='round';
    for(const line of this.lines) {
      const color=this.data.colors[line.state];
      ctx.strokeStyle=color;ctx.lineWidth=1.45*unit;
      for(const [segments,dash] of [[line.solid,[]],[line.dashed,[4*unit,3*unit]]]) {
        ctx.beginPath();ctx.setLineDash(dash);
        for(const seg of segments) {
          const s=clipAmeSegment(seg,box);if(!s)continue;
          ctx.moveTo(px(s[0]),py(s[1]));ctx.lineTo(px(s[2]),py(s[3]));
        }
        ctx.stroke();
      }
      ctx.setLineDash([]);
      if(line.kind!=='isobar')continue;
      for(const p of line.points) {
        if(!AmeOverlay.inside(p.x,p.row.z,box))continue;
        const x=px(p.x),y=py(p.row.z),r=3.7*unit;
        ctx.beginPath();ctx.moveTo(x,y-r);ctx.lineTo(x+r,y);ctx.lineTo(x,y+r);ctx.lineTo(x-r,y);ctx.closePath();
        ctx.fillStyle=p.row.estimated?'white':color;ctx.fill();ctx.stroke();
      }
    }
    const highlighted=this.activeRow?this.lookupPoints():this.picked&&this.selected?.kind==='isobar'?[this.selected]:[];
    for(const p of highlighted) {
      if(!AmeOverlay.inside(p.x,p.row.z,box))continue;
      ctx.beginPath();ctx.arc(px(p.x),py(p.row.z),6.5*unit,0,Math.PI*2);
      ctx.strokeStyle=this.data.colors[p.state];ctx.lineWidth=2*unit;ctx.stroke();
    }
    ctx.restore();
  }

  pickNear(x,z,dx,dz) {
    if(this.unavailable)return false;
    let hit=null,best=1;
    for(const l of this.lines) for(const p of l.points) {
      if(l.kind!=='isobar')continue;
      const d=((p.x-x)/dx)**2+((p.row.z-z)/dz)**2;
      if(d<best){best=d;hit=p;}
    }
    if(!hit)return false;
    this.activeRow=null;this.lookupMessage='';this.picked=hit.key;this.node('inspector').open=true;this.change();return true;
  }

  caption() {
    if(this.unavailable||this.mode==='off')return 'AME2026 overlays off';
    const types=[];
    if(this.limit)types.push('stepped measured-mass limit');
    if(this.isobar&&this.validA)types.push('A = '+this.massA+' isobar (◆ experimental, ◇ estimated)');
    return 'AME2026   ·   '+this.states.map(n=>this.data.states[n]).join(' / ')+'   ·   '+
           (this.scale==='xe'?'Xe-calibrated A/q':'Nominal A/q')+'   ·   '+types.join('   ·   ');
  }
}
