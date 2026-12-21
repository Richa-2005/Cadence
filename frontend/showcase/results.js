// Only verified aggregate rows from the three README protocols, v1 seed 123.
const protocols = {
  paired: {
    title: 'Aalto · Paired confirmation',
    method: '1,000 validation users for calibration. On 1,000 test users, each mode had 1,000 genuine and 999,000 impostor decisions. Comparisons reuse people and probes and are correlated. Both targeted 1% calibration FAR.',
    rows: [['One probe', '0.210194', '0.9997%', '57.90%'], ['Two probes', '0.254892', '0.9578%', '47.00%']],
    finding: 'Genuine rejections fell from 579 to 470 per 1,000. Both the aggregation rule and the cutoff changed. The second sample added a median 9.61 seconds of typing on this dataset. These samples could contain different text.'
  },
  aalto: {
    title: 'Aalto · Original single-session test',
    method: '130,243 training users, 16,280 validation users and 16,279 eligible test users. Cutoffs selected on validation. Test set of 162,667 genuine and 162,667 impostor decisions.',
    rows: [['1% FAR target', '0.209250', '0.9873%', '58.20%'], ['0.1% FAR target', '0.096147', '0.1076%', '91.40%']],
    finding: 'The stricter target rejected over nine in ten genuine attempts. These are two measured operating points from the original test, separate from paired confirmation.'
  },
  cmu: {
    title: 'CMU · Cross-session test',
    method: 'Ten development users for training and calibration across separate sessions. On 41 held-out users, the test included 2,050 genuine and 82,000 impostor decisions.',
    rows: [['1% FAR target', '0.344227', '6.1232%', '44.05%'], ['0.1% FAR target', '0.204624', '1.4049%', '74.20%']],
    finding: 'The test false accept rate exceeded both development targets. The session gap, password and trial sampling differ from Aalto. These thresholds are not used by the local demo.'
  }
};
choices('protocol', name => {
  const {title, method, rows, finding} = protocols[name];
  const metric = (label, column, scale) => `<div><h4>${label} · 0–${scale}%</h4>${bars(
    rows.map(row => [row[0], row[column]]), scale)}</div>`;
  document.querySelector('#measured').innerHTML = `
    <h3>${title}</h3><span class="micro">Offline test · v1 seed 123</span>
    <p><strong>${name==='paired' ? 'Local bundle 1.0.0 policy' : 'Historical benchmark'}</strong> · ${method}</p>
    <div class="metrics">${metric('False accepts',2,7)}${metric('False rejects',3,100)}</div>
    <p>Distance cutoffs (rounded) · ${rows.map(row => row[0]+' '+row[1]).join(' / ')}</p>
    <p><strong>${finding}</strong></p>`;
});

// Matched genuine decisions only. The four counts partition the same test cohort.
document.querySelector('#changes').innerHTML = bars([
  ['Rejected → accepted', '174'], ['Accepted → rejected', '65'],
  ['Rejected both times', '405'], ['Accepted both times', '356']
], 1000);
