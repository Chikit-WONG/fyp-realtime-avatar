const fs = require('node:fs');
const path = require('node:path');
const {createHash} = require('node:crypto');

function loadPlaylist(filename, readFile = fs.readFileSync) {
  const manifest = JSON.parse(readFile(filename, 'utf8'));
  if (!Array.isArray(manifest.turns) || !manifest.turns.length)
    throw new Error('Playlist requires nonempty turns');
  const speaker = manifest.turns[0].speaker_id;
  if (typeof speaker !== 'string' || !speaker.trim())
    throw new Error('Playlist requires explicit speaker_id');
  return manifest.turns.map((turn, index) => {
    if (turn.speaker_id !== speaker) throw new Error('Do not mix speakers in one session');
    if (typeof turn.wav !== 'string' || !turn.wav) throw new Error('Missing WAV');
    const gapMs = turn.gap_ms ?? 15000;
    if (!Number.isFinite(gapMs) || gapMs < 0 || gapMs > 300000)
      throw new Error('Invalid gap_ms');
    const bytes=readFile(path.resolve(path.dirname(filename), turn.wav));
    return {id:turn.id || String(index + 1), speaker_id:speaker,
      text:turn.text || '', kind:turn.kind || 'unspecified', gapMs,
      sha256:createHash('sha256').update(bytes).digest('hex'),wav:bytes.toString('base64')};
  });
}
module.exports = {loadPlaylist};
