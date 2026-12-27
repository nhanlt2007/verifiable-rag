'use strict';
const el = id => document.getElementById(id);
const labels = {10:'Doanh thu thuần',11:'Giá vốn',20:'Lợi nhuận gộp',21:'Thu tài chính',22:'Chi phí tài chính',24:'Liên kết',25:'Bán hàng',26:'Quản lý',30:'Lãi hoạt động',50:'Lãi trước thuế'};
const firms = {DMN:'Domenal',ITC:'Intresco',SVC:'Savico'};
const colors = {20:'#ffba64',21:'#d8b1ff',24:'#93c8be',22:'#fa886b',25:'#e4ab85',26:'#c6afdc',30:'#c3df94'};
const keys = [10,20,30,50], years = ['2023','2024'];
const fmt = n => n.toLocaleString('vi-VN');
const bn = n => (n/1e9).toLocaleString('vi-VN',{minimumFractionDigits:2,maximumFractionDigits:2});
const link = n => 'https://github.com/nhanlt2007/verifiable-rag/blob/9956726a85a5619ad3e17fc8a8b077241dd3c269/demo/tables.json#L'+n+'-L'+(n+8);
let co='DMN', year='2024', code=30, data, errors;
const period = c => c==='SVC'?'9 tháng':'Cả năm';
const facts = () => data[co][year];
function button(parent,title,fn,active) {
  const b=document.createElement('button');
  b.textContent=title; b.onclick=fn;
  if(active!==undefined)b.setAttribute('aria-pressed',String(active));
  parent.append(b); return b;
}
function inspect(k,scroll=false) {
  code=Number(k);
  const v=facts()[k], box=el('inspector');
  box.innerHTML='<div class="key">B02 / Mã '+code+'<span>Trang '+v.page+'</span></div><h3>'+labels[code]+'</h3><b>'+fmt(v.value)+' ₫</b><div class="meta">'+co+' · '+period(co)+' '+year+'</div><blockquote></blockquote><a href="'+link(v.line)+'" target="_blank" rel="noopener">Mở bảng gốc đã lọc ↗</a>';
  const quote=box.querySelector('blockquote');
  const raw=v.source, value=fmt(Math.abs(v.value)), pos=year==='2023'?raw.lastIndexOf(value):raw.indexOf(value);
  if(pos<0) quote.textContent=raw;
  else {
    const mark=document.createElement('mark');mark.textContent=value;
    quote.append(raw.slice(0,pos),mark,raw.slice(pos+value.length));
  }
  for(const b of el('kpis').children)b.setAttribute('aria-pressed',String(+b.dataset.code===code));
  document.querySelectorAll('.flow').forEach(g=>g.setAttribute('aria-pressed',String(+g.dataset.code===code)));
  if(scroll && matchMedia('(max-width:960px)').matches)box.scrollIntoView({block:'nearest'});
}
const mobile=matchMedia('(max-width:620px)');
function chart(){
  const f=facts(), sm=mobile.matches, w=sm?420:760,h=sm?422:350;
  const x=sm?119:158, mid=w/2, H=sm?142:156, value=k=>Math.abs(f[k].value);
  const lhs=[20,21],rhs=[22,25,26,30];
  if(f[24]) (f[24].value>0?lhs:rhs).push(24);
  const total=list=>list.reduce((n,k)=>n+value(k),0);
  const scale=H/Math.max(total(lhs),total(rhs)),diff=total(lhs)-total(rhs);
  let svg='<svg viewBox="0 0 '+w+' '+h+'" aria-label="Phân bổ kết quả kinh doanh"><defs>';
  for(const k of lhs.concat(rhs)){
    svg+='<linearGradient id="g'+k+'"><stop stop-color="'+(lhs.includes(k)?colors[k]:'#ffbe6a')+'" stop-opacity=".86"/><stop offset="1" stop-color="'+(lhs.includes(k)?'#ffbe6a':colors[k])+'" stop-opacity=".66"/></linearGradient>';
  }
  svg+='</defs>';
  for(const side of [lhs,rhs]){
    const left=side===lhs, a=left?x:mid+3, b=left?mid-3:w-x;
    const sizes=side.map(k=>Math.max(52,scale*value(k)+14));
    let y=(h-sizes.reduce((u,v)=>u+v,0))/2, z=(h-H)/2;
    side.forEach((k,i)=>{
      const size=scale*value(k), cy=y+sizes[i]/2, start=cy-size/2;
      const ya=left?start:z,yb=left?z:start,c=(a+b)/2,tx=left?0:b+12;
      const path='M'+a+' '+ya+' C'+c+' '+ya+' '+c+' '+yb+' '+b+' '+yb+' v'+size+' C'+c+' '+(yb+size)+' '+c+' '+(ya+size)+' '+a+' '+(ya+size)+'Z';
      const name=k===24?(left?'Lãi liên kết':'Lỗ liên kết'):labels[k];
      svg+='<g class="flow" role="button" tabindex="0" data-code="'+k+'" aria-label="'+name+' '+bn(value(k))+' tỷ"><path d="'+path+'" fill="url(#g'+k+')" stroke="'+colors[k]+'" stroke-width=".45"/><rect x="'+(left?a-5:b)+'" y="'+start+'" width="5" height="'+Math.max(1,size)+'" fill="'+colors[k]+'"/><text x="'+tx+'" y="'+(cy-5)+'" font-size="'+(sm?13:15)+'" fill="#e6dfd2">'+name+'</text><text x="'+tx+'" y="'+(cy+17)+'" font-size="'+(sm?17:20)+'" font-weight="600" fill="'+colors[k]+'">'+bn(value(k))+'</text></g>';
      y+=sizes[i];z+=size;
    });
  }
  el('stream').innerHTML=svg+'<rect x="'+(mid-3)+'" y="'+((h-H)/2)+'" width="6" height="'+H+'" fill="#ffcc80"/></svg>';
  document.querySelectorAll('.flow').forEach(g=>{
    g.onclick=()=>inspect(g.dataset.code,true);
    g.onkeydown=e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();g.onclick()}};
  });
  el('balance').classList.toggle('alert',Boolean(diff)||!f[24]);
  el('balance').textContent=(diff?'Lệch '+fmt(diff)+' ₫':'Cân bằng đến từng đồng')+' · Xem phép tính mã 30'+(f[24]?'':' (thiếu dòng 24)');
  const sum=el('sum'); sum.replaceChildren('Đối chiếu riêng ngoài 133 phép kiểm tra. ');
  if(!f[24])sum.append('Không có dòng 24 đủ điều kiện nên phép tính chỉ dùng các dòng hiện có. ');
  sum.append(document.createElement('br'));
  [20,21,24,22,25,26,30].filter(k=>f[k]).forEach((k,i)=>{
    if(i)sum.append([20,21,24].includes(k)?' + ':' − ');
    button(sum, k+' ('+fmt(f[k].value)+')',()=>inspect(k,true));
  });
  sum.append(' = '+fmt(diff)+' ₫');
}
function render(){
  for(const [id,items,pick] of [['companies',Object.keys(firms),co],['years',years,year]]){
    el(id).replaceChildren();
    items.forEach(v=>button(el(id),v,()=>{if(id==='years')year=v;else co=v;render();el(id).children[items.indexOf(v)].focus({preventScroll:true})},v===pick));
  }
  el('byline').textContent=co+'  /  '+firms[co]+'   ·   '+period(co)+' '+year+'   ·   Tỷ đồng';
  el('kpis').replaceChildren();
  for(const k of keys){
    const n=facts()[k].value, change=100*(n/data[co]['2023'][k].value-1);
    const b=button(el('kpis'),'',()=>inspect(k,true));
    b.dataset.code=k;

    b.innerHTML='<span>'+labels[k]+'</span><b>'+bn(n)+'</b><em class="'+(change<0?'down':'')+'">'+(year==='2024'?(change<0?'↘ ':'↗ ')+fmt(+change.toFixed(1))+'% so với 2023':'Kỳ đối chiếu')+'</em>';
  }
  bridge(); chart(); inspect(facts()[code]?code:30);
}
function compare(){
  const k=el('metric').value, root=el('bars');
  root.replaceChildren();
  const max=Math.max(...Object.keys(firms).flatMap(c=>years.map(y=>data[c][y][k].value)));
  let csv='company,months,year,line_code,value_vnd\r\n';
  for(const c of Object.keys(firms)){
    const pair=document.createElement('div');pair.className='pair';
    pair.innerHTML='<b>'+c+'<small>'+period(c)+'</small></b>';
    const bar=document.createElement('div');
    for(const y of years){
      const n=data[c][y][k].value;
      csv+=[c,c==='SVC'?9:12,y,k,n].join(',')+'\r\n';
      const b=button(bar,'',()=>{co=c;year=y;code=+k;render();el('inspector').scrollIntoView({block:'center'})});
      b.innerHTML='<span>'+y+'</span><svg><rect width="'+100*n/max+'%" height="12" fill="'+(y==='2023'?'#998b78':'#ffb75c')+'"/></svg><span>'+bn(n)+'</span>';
    }
    pair.append(bar);root.append(pair);
  }
  el('csv').onclick=()=>{
    const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
    a.download='B02-'+k+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1500);
  };
}
function audit(i){
  const v=errors[i], names=['Lợi nhuận sau thuế','Cổ đông công ty mẹ','Cổ đông không kiểm soát'];
  [...el('cases').children].forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
  el('equation').innerHTML='<div class="proof">'+v.company+' · '+v.period+' · Đơn vị đồng</div>'+v.items.map((f,j)=>'<div class="row"><a href="'+link(f.line)+'" target="_blank" rel="noopener">'+f.line_code+' · '+names[j]+' ↗</a><b>'+fmt(f.value_vnd)+'</b></div>').join('')+'<div class="row">60 − 61 − 62<b>'+fmt(v.delta)+' ₫</b></div>';
}
fetch('./ledger.json').then(r=>r.json()).then(d=>{
  data=d.data;errors=d.errors;
  keys.forEach(k=>el('metric').add(new Option(labels[k],k)));
  el('metric').onchange=compare;
  errors.forEach((e,i)=>button(el('cases'),e.company+' · '+(e.role.startsWith('quarter')?'Q3 ':'Cả năm ')+e.period.slice(0,4),()=>audit(i)));
  mobile.onchange=()=>{chart();inspect(code)};
  render();compare();audit(0);
}).catch(e=>{el('byline').textContent='Không mở được bảng dữ liệu. Hãy tải lại trang.';console.error(e)});
function bridge(){
  const a=data[co]['2023'], b=data[co]['2024'], start=a[30].value, end=b[30].value;
  const changes=[20,21,24,22,25,26].filter(k=>a[k]&&b[k]).map(k=>({
    k,label:labels[k],n:(b[k].value-a[k].value)*([22,25,26].includes(k)?-1:1)
  }));
  const rest=end-start-changes.reduce((s,r)=>s+r.n,0);
  const strongest=changes.reduce((a,b)=>Math.abs(a.n)>Math.abs(b.n)?a:b);
  el('change').textContent=co+' · Lãi hoạt động '+(end>start?'tăng ':'giảm ')+bn(Math.abs(end-start))+' tỷ';
  el('explain').textContent='Trong các dòng có đủ hai kỳ, '+strongest.label.toLowerCase()+' đóng góp lớn nhất về độ lớn ('+(strongest.n>0?'+':'')+bn(strongest.n)+' tỷ đồng). Chi phí tăng làm giảm lợi nhuận. Chọn từng thanh để mở nguồn.';
  if(rest)changes.push({label:'Phần còn lại',n:rest});
  const steps=[{label:period(co)+' 2023',k:30,n:start},...changes,{label:period(co)+' 2024',k:30,n:end}];
  let z=0;
  for(const s of steps){s.a=s.k===30?0:z;z=s.b=s.a+s.n}
  const max=Math.max(...steps.map(s=>s.b)),min=Math.min(0,...steps.map(s=>s.b));
  const x=n=>100*(n-min)/(max-min);
  el('steps').replaceChildren();
  steps.forEach((s,i)=>{
    const btn=button(el('steps'),'',()=>{
      if(!s.k){el('caveat').scrollIntoView({block:'center'});return}
      year=i?'2024':'2023';code=s.k;render();el('inspector').scrollIntoView({block:'center'});
    });
    btn.innerHTML='<span>'+s.label+'</span><svg><rect x="'+x(Math.min(s.a,s.b))+'%" width="'+Math.abs(x(s.b)-x(s.a))+'%" height="18" fill="'+(s.k===30?'#ffbc6f':s.n<0?'#f18a70':'#bad5a6')+'"/><path d="M0 22 H1500" stroke="#373630"/></svg><span>'+(s.k!==30&&s.n>0?'+':'')+(Math.abs(s.n)<1e6?fmt(s.n)+' ₫':bn(s.n))+'</span>';
  });
  el('caveat').textContent='Đơn vị tỷ đồng, tính trên dữ liệu gốc rồi mới làm tròn. '+(co==='ITC'?'Thiếu mã 24 năm 2024. Phần còn lại gồm ảnh hưởng chưa tách được.':co==='SVC'?'Hai kỳ cùng 9 tháng. Phần còn lại phản ánh sai lệch 1 đồng của 2023.':'Các biến động cộng lại khớp chênh lệch mã 30.');
}
