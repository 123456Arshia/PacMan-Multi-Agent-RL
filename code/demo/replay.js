// Each frame lists the evader and two pursuers, in zero-based [x,y] cells.
const center=([x,y])=>[20*x+10,20*y+10];
const colors=['#ffcb63','#61e7b3','#a6bdff'];
const shapes=['<circle r="9"/>','<rect x="-8" y="-8" width="16" height="16" rx="2"/>',
              '<path d="M0 -11L11 0 0 11 -11 0Z"/>'];

function setLayout(board,grid){
  const w=grid[0].length,h=grid.length;
  board.setAttribute('viewBox','0 0 '+20*w+' '+20*h);
  let paths='';
  grid.forEach((row,y)=>[...row].forEach((cell,x)=>{
    if(cell!=='.')return;
    const [cx,cy]=center([x,y]);
    paths+='M'+cx+' '+cy;
    if(row[x+1]==='.')paths+='h20h-20';
    if(grid[y+1]?.[x]==='.')paths+='v20v-20';
    if(x===0&&row[w-1]==='.')paths+='h-10M'+20*w+' '+cy+'h-10';
    if(y===0&&grid[h-1][x]==='.')paths+='M'+cx+' 0v10M'+cx+' '+20*h+'v-10';
  }));
  board.innerHTML='<path d="'+paths+'" fill="none" stroke="#34535d" stroke-width="15" stroke-linecap="round" stroke-linejoin="round"/><g></g>';
}

function drawMove(board,run,t){
  const pts=run.frames[t];
  let out='';
  for(let i=0;i<3;i++){
    for(let k=Math.max(1,t-11);k<=t;k++){
      const [x,y]=center(run.frames[k-1][i]),[u,v]=center(run.frames[k][i]);
      // Show a wrap as two half-steps at the edges, never a line through a wall.
      let segment='M'+x+' '+y;
      if(Math.abs(x-u)>20)segment+='h'+Math.sign(x-u)*10+'M'+u+' '+v+'h'+Math.sign(u-x)*10;
      else if(Math.abs(y-v)>20)segment+='v'+Math.sign(y-v)*10+'M'+u+' '+v+'v'+Math.sign(v-y)*10;
      else segment+='L'+u+' '+v;
      out+='<path d="'+segment+'" stroke="'+colors[i]+'" opacity="'+(.9-(t-k)*.064)+'" stroke-width="5" stroke-linecap="round"/>';
    }
  }
  pts.forEach((p,i)=>{
    const [x,y]=center(p), same=pts.map((v,j)=>String(v)===String(p)?j:-1).filter(j=>j>=0);
    const scale=same.length===1?1:.7;
    const offset=10*(same.indexOf(i)-(same.length-1)/2);
    out+='<g transform="translate('+(x+offset)+' '+y+') scale('+scale+')" stroke="#102d38" stroke-width="2" fill="'+colors[i]+'">'+shapes[i]+'</g>';
  });
  board.lastElementChild.innerHTML=out;
  board.setAttribute('aria-label','Move '+t+'. Evader at '+pts[0]+', A at '+pts[1]+', B at '+pts[2]+'. Trails show the last twelve moves.');
}
