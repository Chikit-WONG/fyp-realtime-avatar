"use strict";
// Recording-only taps: neither microphone/input nor received audio is fed back
// into the outgoing call. Keep response-latency meters on received audio alone.
function createDuplexRecordingMix(context, outgoingInput, incomingAvatar) {
  if (!outgoingInput.getAudioTracks().length || !incomingAvatar.getAudioTracks().length) {
    throw new Error("Both input and avatar audio tracks are required for recording");
  }
  const destination = context.createMediaStreamDestination();
  const sources = [outgoingInput, incomingAvatar].map(stream => context.createMediaStreamSource(stream));
  const gains = sources.map(source => {
    const gain = context.createGain();
    gain.gain.value = 0.5; // Deterministic headroom, including simultaneous speech.
    source.connect(gain);
    gain.connect(destination);
    return gain;
  });
  let closed = false;
  return {
    stream: destination.stream,
    gains: { outgoing_input: 0.5, incoming_avatar: 0.5 },
    close() {
      if (closed) return;
      closed = true;
      sources.forEach(node => node.disconnect());
      gains.forEach(node => node.disconnect());
      destination.stream.getTracks().forEach(track => track.stop());
      // Never stop the caller's original tracks: the call owns those.
    }
  };
}
