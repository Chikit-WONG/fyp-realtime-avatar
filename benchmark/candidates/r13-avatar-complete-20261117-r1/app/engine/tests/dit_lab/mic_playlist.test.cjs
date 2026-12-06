const {test} = require('node:test');
const assert = require('node:assert/strict');
const {loadPlaylist} = require('./mic_playlist.cjs');
const read = manifest => (filename) => filename.endsWith('.json')
  ? JSON.stringify(manifest) : Buffer.from('wav-bytes');
test('playlist preserves speaker, text, gap and fixture bytes', () => {
  const manifest={turns:[{speaker_id:'s',wav:'one.wav',text:'hello',gap_ms:0},
    {speaker_id:'s',wav:'two.wav',kind:'synthetic'}]};
  const result=loadPlaylist('/fixtures/cases.json',read(manifest));
  assert.equal(result[0].gapMs,0);assert.equal(result[1].gapMs,15000);
  assert.equal(result[0].text,'hello');assert.equal(result[1].kind,'synthetic');
  assert.equal(Buffer.from(result[0].wav,'base64').toString(),'wav-bytes');
});
test('playlist rejects invalid or mixed speaker cases before connecting', () => {
  for(const turns of [[],[{wav:'one.wav'}],
    [{speaker_id:'s',wav:'one.wav'},{speaker_id:'other',wav:'two.wav'}],
    [{speaker_id:'s',wav:'one.wav',gap_ms:-1}],
    [{speaker_id:'s',wav:'one.wav',gap_ms:'100'}]])
    assert.throws(()=>loadPlaylist('/fixtures/cases.json',read({turns})));
});
