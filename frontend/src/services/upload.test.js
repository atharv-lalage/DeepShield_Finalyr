import test from 'node:test';
import assert from 'node:assert/strict';
import { analyzeUpload, validateUpload } from './upload.js';

const file = new File(['content'], 'test.png', { type: 'image/png' });
const response = (label, explanation = null) => Response.json({
  verdict: { label, confidence: 0.87 }, technical: {}, explanation,
});

test('upload validation matches image and video boundaries', () => {
  for (const [type, mb] of [['image/png', 20], ['video/mp4', 500]]) {
    const size = mb * 1024 * 1024;
    assert.equal(validateUpload({ type, size }), null);
    assert.match(validateUpload({ type, size: size + 1 }), /exceeds/);
    assert.match(validateUpload({ type, size: 0 }), /empty/);
  }
  assert.match(validateUpload({ type: 'image/bmp', size: 1 }), /Unsupported/);
});

test('video prediction survives unavailable explanation without invented regions', async t => {
  const paths = [];
  t.mock.method(globalThis, 'fetch', async path => {
    paths.push(path);
    return paths.length === 1 ? response('uncertain') : new Response(null, { status: 503 });
  });
  const state = {};
  const video = new File(['data'], 'clip.mp4', { type: 'video/mp4' });
  await analyzeUpload(video, new AbortController().signal, patch => Object.assign(state, patch));
  assert.deepEqual(paths, ['/detect/video', '/detect/explain']);
  assert.equal(state.status, 'suspicious');
  assert.equal(state.result.confidence, 87);
  assert.deepEqual(state.result.regions, []);
  assert.deepEqual(state.result.issues, []);
  assert.equal(state.explaining, false);
});

test('a late result cannot replace a newer scan', async t => {
  const late = Promise.withResolvers();
  const first = new AbortController();
  t.mock.method(globalThis, 'fetch', async (_, options) =>
    options.signal === first.signal ? late.promise : response('real', 'New'));
  const state = {};
  const update = patch => Object.assign(state, patch);
  const pending = analyzeUpload(file, first.signal, update);
  first.abort();
  await analyzeUpload(file, new AbortController().signal, update);
  late.resolve(response('fake', 'Old'));
  await pending;
  assert.equal(state.status, 'real');
  assert.equal(state.result.explanation, 'New');
});

test('server errors leave the analyzing state', async t => {
  t.mock.method(console, 'error', () => {});
  t.mock.method(globalThis, 'fetch', async () => Response.json({ detail: 'Invalid image' }, { status: 400 }));
  const state = {};
  await analyzeUpload(file, new AbortController().signal, patch => Object.assign(state, patch));
  assert.equal(state.status, 'error');
  assert.equal(state.error, 'Invalid image');
  assert.equal(state.result, null);
});

test('uncertain image retains the fake score separately from binary support', async t => {
  t.mock.method(globalThis, 'fetch', async () => Response.json({
    media_type: 'image', verdict: { label: 'uncertain', confidence: 0.56, fake_score: 0.44 },
    technical: {}, explanation: 'Uncertain',
  }));
  const state = {};
  await analyzeUpload(file, new AbortController().signal, patch => Object.assign(state, patch));
  assert.equal(state.result.fakeScore, 44);
  assert.equal(state.result.confidence, 56);
});
