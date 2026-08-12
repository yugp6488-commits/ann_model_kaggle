const wells = {
  '000d7d20': { ps:12909, base:11502, ci:22.4, confidence:.91, rows:3836 },
  '00bbac68': { ps:13112, base:11774, ci:18.7, confidence:.94, rows:4312 },
  '00e12e8b': { ps:12744, base:11428, ci:26.1, confidence:.87, rows:5041 }
};
let uploaded = null;
const $ = id => document.getElementById(id);
const selector = $('well-selector'), slider = $('depth-slider');

function fmt(n) { return new Intl.NumberFormat('en-US', { maximumFractionDigits: 1 }).format(n); }
function activeWell() { return wells[selector.value]; }
function updateCards() {
  const d = activeWell(), pct = Number(slider.value), md = d.ps + pct * 3, tvt = d.base - pct * .62;
  $('ps-value').textContent = `MD ${fmt(d.ps)} ft`; $('tvt-value').textContent = `${fmt(tvt)} ft`;
  $('depth-value').textContent = `at MD ${fmt(md)} ft`; $('confidence-value').textContent = `± ${d.ci} ft`;
  $('match-value').textContent = d.confidence.toFixed(2); drawChart(d, pct); fillTable(d, pct);
}
function path(points) { return points.map((p,i)=>`${i?'L':'M'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' '); }
function drawChart(d, selected) {
  const svg = $('prediction-chart'), x0=78, width=860, psX=420, topY=48, bottomY=268;
  const gr=[], tvt=[], upper=[], lower=[];
  for(let i=0;i<=80;i++){ const x=x0+i*width/80, wave=Math.sin(i*.34)*25+Math.cos(i*.71)*14; gr.push([x,topY+60-wave]); const y=bottomY-i*.57+Math.sin(i*.28)*12; tvt.push([x,y]); upper.push([x,y-15]); lower.push([x,y+15]); }
  const band = `${path(upper)} ${path(lower.reverse()).replace('M','L')} Z`;
  svg.innerHTML = `<rect x="78" y="27" width="860" height="140" fill="#fbfcfd" stroke="#dfe6ed"/><rect x="78" y="225" width="860" height="140" fill="#fbfcfd" stroke="#dfe6ed"/><g stroke="#e6ebf0">${[62,97,132,260,295,330].map(y=>`<path d="M78 ${y}H938"/>`).join('')}</g><path d="${path(gr)}" fill="none" stroke="#2479d4" stroke-width="2.5"/><path d="${band}" fill="#ef8734" opacity=".18"/><path d="${path(tvt)}" fill="none" stroke="#ef8734" stroke-width="2.8"/><path d="M${psX} 27V365" stroke="#dc5050" stroke-width="1.5" stroke-dasharray="6 5"/><text x="${psX+6}" y="43" fill="#b93c3c" font-size="12">Prediction start</text><text x="15" y="103" fill="#718092" font-size="12">GR (API)</text><text x="15" y="300" fill="#718092" font-size="12">TVT (ft)</text><text x="435" y="415" fill="#718092" font-size="12">Measured depth (ft)</text>${[0,25,50,75,100].map(v=>`<text x="${x0+v*width/100-15}" y="390" fill="#718092" font-size="11">${fmt(d.ps-120+v*4)}</text>`).join('')}<circle cx="${x0+selected*width/100}" cy="${bottomY-selected*.57+Math.sin(selected*.224)*12}" r="5" fill="#ef8734" stroke="white" stroke-width="2"/>`;
}
function fillTable(d, pct) {
  const body = $('prediction-table'); body.innerHTML = '';
  for(let i=0;i<7;i++){ const offset=Math.max(0,pct-9+i*3), md=d.ps+offset*3, tvt=d.base-offset*.62+Math.sin(offset)*3; const tr=document.createElement('tr'); tr.innerHTML=`<td>${selector.value}_${Math.round(offset+1442)}</td><td>${fmt(md)}</td><td>${fmt(tvt)}</td><td>${(d.confidence-(i%3)*.01).toFixed(2)}</td>`; body.appendChild(tr); }
}
function toast(message) { const t=$('toast'); t.textContent=message;t.classList.add('visible');setTimeout(()=>t.classList.remove('visible'),2500); }
selector.addEventListener('change',updateCards); slider.addEventListener('input',updateCards);
$('export-button').addEventListener('click',()=>{ if(uploaded){ const blob=new Blob([uploaded],{type:'text/csv'}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='submission.csv';a.click();URL.revokeObjectURL(a.href); } else toast('Upload submission.csv first to export real predictions.'); });
$('csv-input').addEventListener('change',event=>{ const file=event.target.files[0]; if(!file)return; const reader=new FileReader(); reader.onload=()=>{ uploaded=reader.result; const lines=uploaded.trim().split(/\r?\n/); if(!/^id,tvt/i.test(lines[0])) return toast('Use a CSV with id,tvt columns.'); $('data-status').textContent=`${lines.length-1} uploaded predictions`; $('data-status').style.background='#e7f5ec'; $('data-status').style.color='#23744b'; toast('Submission loaded. You can export it again.'); }; reader.readAsText(file); });
updateCards();
