// Launched only by scripts.browser_check against a disposable SQLite database.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { chromium } from 'playwright-core';

const [portText, token] = readFileSync(0, 'utf8').split(' ');
const port = Number(portText);
assert(token);
assert(Number.isInteger(port) && port > 0);
const origin = 'http://127.0.0.1:' + port;
const browser = await chromium.launch({channel: 'chrome', headless: true});
try {
  const page = await browser.newPage();
  page.setDefaultTimeout(8000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  const button = name => page.getByRole('button', { name, exact: true });
  const get = async path => {
    const response = await page.request.get(origin + '/api/' + path);
    assert(response.ok());
    return response.json();
  };
  const recordings = async () => (await get('research/recordings')).recordings;
  const isolation = await page.request.get(origin + '/_browser_check');
  assert.deepEqual(await isolation.json(), {token});
  const health = await get('health');
  console.log('Chrome', browser.version(), 'bundle', health.bundle_version);
  assert(health.ready && health.paired_ready);
  assert.equal((await page.request.get(origin + '/api/profiles')).status(), 401);
  await page.goto(origin);
  await page.getByText('Local model connected').waitFor();
  const type = async (delay = 35) => {
    const input = page.getByLabel('Type this phrase');
    await input.click();
    await page.keyboard.type(health.phrase, {delay});
    assert.equal(await input.inputValue(), health.phrase);
  };
  const submit = async (name, path) => {
    const pending = page.waitForResponse(r => r.url() === origin + '/api/' + path);
    await button(name).click();
    const response = await pending;
    assert(response.ok(), path + ' returned ' + response.status());
    return response.json();
  };
  const verify = async (count, delay) => {
    await page.getByLabel('Typing attempts').selectOption(String(count));
    if (count === 2) {
      await type(delay);
      await button('Save first attempt').click();
      await page.getByText('ATTEMPT 2 OF 2').waitFor();
    }
    await type(delay);
    const result = await submit('Compare my rhythm', 'verify');
    assert.equal(result.attempts, count);
    assert.equal(result.distances.length, count);
    assert.equal(result.distance, result.distances.reduce((a,b) => a+b, 0) / count);
    assert.equal(result.threshold, count === 1 ? 0.21019408793801697 : 0.25489183794256753);
    assert.equal(result.accepted, result.distance <= result.threshold);
    const label = result.accepted ? 'Accepted' : 'Not accepted';
    await page.getByRole('heading', {name:label, exact:true}).waitFor();
    assert.deepEqual(await page.locator('.score-numbers strong').allTextContents(),
      [result.distance.toFixed(4), result.threshold.toFixed(4)]);
    if (count === 2) await page.getByText(/Combined from two attempts/).waitFor();
    console.log(count, 'probe(s)', label, result.distance.toFixed(4), 'cutoff', result.threshold.toFixed(4));
  };

  await page.getByLabel('What should we call you?').fill('Synthetic');
  const settings = page.getByText('Volunteer recording', {exact:true});
  await settings.click();
  const consent = page.getByLabel(/I agree to save/);
  await consent.check();
  await page.getByLabel(/alias code/).fill('synthetic');
  await page.getByLabel('Current session code').fill('run1');
  for (let i = 0; i < 4; i++) {
    await type();
    await button('Save attempt').click();
  }
  await type();
  const profile = await submit('Create my reference', 'enrol');
  await page.getByText(/Your reference is ready/).waitFor();
  await verify(1, 35);
  await verify(2, 160);
  const before = await recordings();
  assert.deepEqual(before.map(r => r.sample.features.length), [5,1,2]);
  // An independent Chrome cookie jar must have no access to the first profile.
  console.log('Opening isolated visitor context');
  const visitor = await browser.newPage();
  visitor.setDefaultTimeout(8000);
  await visitor.goto(origin);
  await visitor.getByText('Local model connected').waitFor();
  const other = visitor.request;
  assert.deepEqual(await (await other.get(origin + '/api/profiles')).json(), []);
  const attempt = {text: health.phrase, events: Array.from(health.phrase, (_,i) =>
    ({press: i*120, release: i*120+70}))};
  const enrollment = {name:'Other', attempts:Array(5).fill(attempt)};
  assert.equal((await other.post(origin + '/api/enrol', {
    data:{...enrollment, replace_profile_id:profile.id}
  })).status(), 404);
  assert.equal((await other.post(origin + '/api/verify', {
    data:{profile_id:profile.id, attempt}
  })).status(), 404);
  const recordsUrl = origin + '/api/research/recordings';
  assert.deepEqual((await (await other.get(recordsUrl)).json()).recordings, []);
  assert.equal((await (await other.delete(recordsUrl)).json()).deleted, 0);
  assert.deepEqual(await recordings(), before);
  console.log('Visitor denied cross-session access');
  const created = await other.post(origin + '/api/enrol', {data:{...enrollment,
    recording:{consent:true, participant:'other', session:'test'}}});
  assert(created.ok());
  assert.deepEqual(await recordings(), before);
  const visitorState = await visitor.context().storageState();
  await visitor.close();
  console.log('Checking owner deletion');
  await page.bringToFront();
  const remove = button('Delete volunteer recordings');
  page.once('dialog', dialog => { console.log('Cancel deletion'); return dialog.dismiss(); });
  await remove.click();
  assert.deepEqual(await recordings(), before);
  page.once('dialog', dialog => { console.log('Confirm deletion'); return dialog.accept(); });
  await remove.click();
  await page.getByText('Volunteer recordings deleted (3).', {exact:false}).waitFor();
  assert.deepEqual(await recordings(), []);
  console.log('Confirmed three deletions');
  assert.equal(await consent.isChecked(), false, 'Recording still enabled after deletion');
  await verify(1, 35);
  await page.reload();
  await page.getByText('Local model connected').waitFor();
  await button('Verify').click();
  await page.getByLabel('Compare against').selectOption(String(profile.id));
  assert.deepEqual(await get('profiles'), [profile]);
  await verify(1, 35);
  assert.deepEqual(await recordings(), []);
  const returning = await browser.newContext({storageState:visitorState});
  assert.equal((await (await returning.request.get(recordsUrl)).json()).recordings.length, 1);
  console.log('PASS: independent browser session denied access and retained its own recording.');
  assert.deepEqual(errors, []);
  console.log('PASS: cancellation preserved 3 records, deletion removed 3, profile survived reload.');
} finally {
  await browser.close();
}
