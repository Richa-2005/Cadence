// Node-only, independent of Vite, public/, .env, API code and model artefacts.
import {readFileSync, writeFileSync, mkdirSync, readdirSync, lstatSync, existsSync, realpathSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {join} from 'node:path';
import assert from 'node:assert/strict';

const root = fileURLToPath(new URL('.', import.meta.url));
export const output = join(root, '../dist-showcase');
const read = name => readFileSync(join(root, name), 'utf8');
const digest = bytes => createHash('sha256').update(bytes).digest('hex');
const demoDigest = '3130a2c9309819f42fed733dd12e93d10ad98e71d48e6622e495e13579e5b019';

function assemble() {
  const files = new Map();
  const page = read('index.html').replace('DEMO_PANEL', read('demo.html'));
  const script = ['site.js', 'results.js', 'demo.js'].map(read).join('\n');
  for (const [name, text] of [['index.html', page], ['site.js', script], ['site.css', read('site.css')],
                             ['mark.svg', read('mark.svg')], ['_headers', read('_headers')]]) {
    files.set(name, Buffer.from(text));
  }
  const movie = readFileSync(join(root, '../../media/cadence-demo.mp4'));
  assert.equal(digest(movie), demoDigest, 'Unexpected recording');
  files.set('cadence-demo.mp4', movie);
  return files;
}

export function inspect() {
  const expected = assemble();
  const inventory = JSON.parse(read('inventory.json'));
  assert(!lstatSync(output).isSymbolicLink());
  assert.deepEqual(readdirSync(output).sort(), [...expected.keys()].sort(), 'Unexpected build contents');
  assert.deepEqual(Object.keys(inventory).sort(), [...expected.keys()].sort());
  for (const [file, bytes] of expected) {
    const path = join(output, file);
    assert(lstatSync(path).isFile());
    const actual = readFileSync(path);
    assert(actual.equals(bytes), file);
    assert.equal(digest(actual), inventory[file], 'Review changed asset: '+file);
    assert(actual.length < 25*1024*1024);
    if (!file.endsWith('.mp4')) {
      // Only the six explicit footer destinations are allowed, never as subresources.
      const source = actual.toString()
        .replace('<a href="https://doi.org/10.1145/3173574.3174220"', '')
        .replace('<a href="https://userinterfaces.aalto.fi/136Mkeystrokes/"', '')
        .replace('<a href="https://doi.org/10.1109/DSN.2009.5270346"', '')
        .replace('<a href="https://www.cs.cmu.edu/~keystroke/"', '')
        .replace('<a href="https://www.linkedin.com/in/richa-gupta-cse"', '')
        .replace('<a href="https://github.com/Richa-2005"', '');
      assert(!/https?:\/\/(?!www\.w3\.org\/2000\/svg)|\/api\/|\/v1\/verify|\.sqlite|\.onnx|\.pt\b|normalizer\.json|bearer |private key|VITE_|process\.env|\/Users\/|data:|<input|<form|fetch\(|sendBeacon|XMLHttpRequest|WebSocket|localStorage|sessionStorage|indexedDB|document\.cookie|performance\.now|key(?:down|up|press)/i.test(source), file);
    }
    console.log(file, actual.length, 'bytes', digest(actual));
  }
}

if (process.argv[1] && realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const files = assemble();
  if (process.argv[2] === '--digests') {
    console.log(JSON.stringify(Object.fromEntries([...files].map(([k,v])=>[k,digest(v)])), null, 2));
  } else {
    if (process.argv[2] !== '--inspect') {
      const inventory = JSON.parse(read('inventory.json'));
      if (!existsSync(output)) mkdirSync(output);
      assert(lstatSync(output).isDirectory());
      for (const name of readdirSync(output)) {
        const stat = lstatSync(join(output, name));
        assert(files.has(name) && stat.isFile() && stat.nlink === 1, 'Use a clean build directory');
      }
      for (const [name, bytes] of files) assert.equal(digest(bytes), inventory[name], 'Review '+name);
      for (const [name, bytes] of files) writeFileSync(join(output, name), bytes);
    }
    inspect();
  }
}
