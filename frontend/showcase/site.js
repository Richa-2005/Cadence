// All interactions read fixed illustrations or measured aggregates. No visitor input.
function choices(attribute, render) {
  const buttons = [...document.querySelectorAll('[data-' + attribute + ']')];
  function select(selected) {
    buttons.forEach(button => button.setAttribute('aria-pressed', String(button === selected)));
    render(selected.dataset[attribute]);
  }
  buttons.forEach(button => button.addEventListener('click', () => select(button)));
  if (buttons.length) select(buttons.find(b => b.getAttribute('aria-pressed') === 'true'));
}

choices('trace', mode => {
  const intervals = mode === '0'
    ? [[0, 110], [80, 185], [200, 300], [275, 360]]
    : [[0, 65], [115, 170], [220, 280], [330, 390]];
  const axis = [0, 100, 200, 300, 400].map(t =>
    `<path d="M${t+10} 26v140" stroke="#d8cfbc" stroke-dasharray="3 4"/>
     <text x="${t+10}" y="16" text-anchor="${t===0?'start':t===400?'end':'middle'}">${t}${t===400?' ms':''}</text>`);
  const bars = intervals.map(([start, end], i) =>
    `<g transform="translate(${start+10} ${32+i*35})">
       <rect width="${end-start}" height="26" rx="6" fill="${i===1?'#a34327':'#425e4b'}"/>
       <text x="${(end-start)/2}" y="18" fill="white" text-anchor="middle">${'TYPE'[i]}</text>
     </g>`);
  document.querySelector('#trace').innerHTML = [...axis, ...bars].join('');
  document.querySelector('#explain').textContent = mode === '0'
    ? 'Y starts 30 ms before T lifts. Their up–down interval is −30 ms.'
    : 'Y starts 50 ms after T lifts. Their up–down interval is +50 ms.';
});

function bars(rows, maximum) {
  return rows.map(([label, value], i) => `
    <div class="reading"><span>${label}</span><strong>${value}</strong></div>
    <div class="track ${i%2?'alt':''}" aria-hidden="true"><svg width="100%" height="12">
      <rect width="${100*parseFloat(value)/maximum}%" height="12" fill="${i%2?'#263e34':'#a34327'}"/>
    </svg></div>`).join('');
}

// D1 loopback medians in milliseconds, from src/public_api/README.md.
choices('length', length => {
  const [one, httpOne, two, httpTwo] = length === '19'
    ? ['0.718', '1.382', '0.809', '1.407'] : ['1.480', '2.329', '1.785', '2.682'];
  document.querySelector('#latency').innerHTML = bars([
    ['One probe · comparison', one+' ms'], ['One probe · HTTP', httpOne+' ms'],
    ['Two probes · comparison', two+' ms'], ['Two probes · HTTP', httpTwo+' ms']
  ], 3) + '<small>Common scale from 0 to 3 ms</small>';
});
