// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { App } from './main';

const phrase = 'the rhythm is yours';
const profile = { id: 7, name: 'Ada', phrase };
const request = vi.fn<typeof fetch>();
const response = (data: unknown, status = 200) => Response.json(data, {status});
const decision = {
  accepted: true, distance: .1, distances: [.1], threshold: .21, attempts: 1,
  decision_policy: {source: 'Aalto development'},
};
const field = (label: string) => screen.getByLabelText(label) as HTMLInputElement;
const change = (label: string, value: string) => fireEvent.change(field(label), {target: {value}});
const click = (text: string) => fireEvent.click(screen.getByText(text));
const payload = () => JSON.parse(String(request.mock.calls.at(-1)?.[1]?.body));

beforeEach(() => {
  vi.stubGlobal('fetch', request);
  Element.prototype.scrollIntoView = vi.fn();
});
afterEach(() => {
  cleanup();
  request.mockReset();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

async function start(verify = false) {
  request.mockResolvedValueOnce(response({ ready: true, paired_ready: true }))
         .mockResolvedValueOnce(response(verify ? [profile] : []));
  render(<App />);
  await screen.findByText('Local model connected');
  if (verify) {
    click('Verify');
    await screen.findByText('Ada');
    change('Compare against', '7');
  }
}

function typePhrase() {
  const input = field('Type this phrase');
  for (const key of phrase) {
    const code = key === ' ' ? 'Space' : 'Key' + key.toUpperCase();
    fireEvent.keyDown(input, {key, code});
    fireEvent.keyUp(input, {key, code});
  }
  fireEvent.change(input, {target: {value: phrase}});
}

it('posts five complete captures together and selects the new profile', async () => {
  await start();
  change('What should we call you?', 'Ada');
  for (let i = 0; i < 4; i++) {
    typePhrase();
    click('Save attempt');
  }
  expect(request).toHaveBeenCalledTimes(2);
  request.mockResolvedValueOnce(response(profile));
  typePhrase();
  click('Create my reference');
  await screen.findByText(/Your reference is ready/);
  expect(field('Compare against').value).toBe('7');
  expect(request).toHaveBeenLastCalledWith('/api/enrol', expect.objectContaining({method:'POST'}));
  expect(payload().attempts).toHaveLength(5);
  for (const attempt of payload().attempts) {
    expect(attempt.text).toBe(phrase);
    expect(attempt.events).toHaveLength(phrase.length);
    for (const event of attempt.events) expect(event.release).toBeGreaterThanOrEqual(event.press);
  }
});

it('blocks paste, auto-repeat and interrupted captures', async () => {
  await start();
  const input = field('Type this phrase');
  expect(fireEvent.paste(input)).toBe(false);
  expect(screen.getByText(/pasting has no timing/)).toBeTruthy();
  expect(fireEvent.keyDown(input, {key:'a', code:'KeyA', repeat:true})).toBe(false);
  fireEvent.keyDown(input, {key:'a', code:'KeyA'});
  fireEvent.change(input, {target:{value:'a'}});
  fireEvent.blur(input);
  expect(input.value).toBe('');
  expect(screen.getByText(/Capture was interrupted/)).toBeTruthy();
});

it('rejects wrong text and missing key timings before submission', async () => {
  await start(true);
  click('Compare my rhythm');
  expect(screen.getByText(/complete phrase exactly/)).toBeTruthy();
  change('Type this phrase', phrase);
  click('Compare my rhythm');
  expect(screen.getByText(/Release all keys/)).toBeTruthy();
  expect(request).toHaveBeenCalledTimes(2);
});

it('clears previous acceptance on failed retry and allows resubmission', async () => {
  await start(true);
  request.mockResolvedValueOnce(response(decision));
  typePhrase();
  click('Compare my rhythm');
  await screen.findByText('Accepted');
  expect(payload()).toEqual({profile_id:7, attempt:{text:phrase, events:expect.any(Array)},
    recording:{consent:false, participant:'', session:''}});
  expect(screen.getByText('0.2100')).toBeTruthy();
  request.mockResolvedValueOnce(response({detail:'Invalid timing sequence'}, 422));
  typePhrase();
  click('Compare my rhythm');
  await screen.findByText('Invalid timing sequence');
  expect(screen.queryByText('Accepted')).toBeNull();
  request.mockResolvedValueOnce(response(decision));
  click('Compare my rhythm');
  await screen.findByText('Accepted');
});

it('submits two probes only after both captures and shows rejection', async () => {
  await start(true);
  change('Typing attempts', '2');
  typePhrase();
  click('Save first attempt');
  expect(request).toHaveBeenCalledTimes(2);
  request.mockResolvedValueOnce(response({...decision, attempts:2, accepted:false,
    distance:.4, distances:[.3,.5], threshold:.25}));
  typePhrase();
  click('Compare my rhythm');
  await screen.findByText('Not accepted');
  expect(payload().attempts).toHaveLength(2);
  expect(payload()).not.toHaveProperty('attempt');
  expect(screen.getByText(/0.3000 and 0.5000/)).toBeTruthy();
});

it('locks profile and mode while comparing', async () => {
  await start(true);
  request.mockImplementationOnce(() => new Promise(() => {}));
  typePhrase();
  click('Compare my rhythm');
  expect(field('Compare against').disabled).toBe(true);
  expect((screen.getByText('Enrol') as HTMLButtonElement).disabled).toBe(true);
  expect((screen.getByText('Change my reference') as HTMLButtonElement).disabled).toBe(true);
});

it('requires valid codes before opt-in recording', async () => {
  await start(true);
  click('Volunteer recording');
  fireEvent.click(screen.getByLabelText(/I agree to save/));
  typePhrase();
  click('Compare my rhythm');
  expect(screen.getByText(/Enter participant and session codes/)).toBeTruthy();
  expect(request).toHaveBeenCalledTimes(2);
});

it('keeps submission disabled if the API is offline', async () => {
  request.mockRejectedValue(new Error('offline'));
  render(<App />);
  await screen.findByText(/Start the local API/);
  expect((screen.getByText('Save attempt') as HTMLButtonElement).disabled).toBe(true);
});

it('limits consent to one completed submission and clears the codes', async () => {
  await start(true);
  click('Volunteer recording');
  const consent = screen.getByLabelText(/I agree to save/) as HTMLInputElement;
  expect(consent.checked).toBe(false);
  fireEvent.click(consent);
  change('Person currently typing · alias code', 'p01');
  change('Current session code', 'visit2');
  request.mockResolvedValueOnce(response(decision));
  typePhrase();
  click('Compare my rhythm');
  await screen.findByText(/Verification samples saved/);
  expect(payload().recording).toEqual({consent:true, participant:'p01', session:'visit2'});
  expect(consent.checked).toBe(false);
  fireEvent.click(consent);
  expect(field('Person currently typing · alias code').value).toBe('');
  expect(field('Current session code').value).toBe('');
});
