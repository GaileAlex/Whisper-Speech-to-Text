"""Measures of a short recording of a few words for the pronunciation exercises of lesson 0 of the Estonian course
(2026-12-08) and of the English one (2026-12-12): the words are found by the pauses between them, then every word gets
the length of its sounds and the formants of its loudest vowel. The exercises compare the words of a pair said by the same speaker one after another
(kas - kass, korv - kõrv), so the numbers need no calibration to a voice, a microphone or a speed.

Whisper is not used: on one short word it takes the more frequent word (kass -> kas, luku -> lugu) even when the
sounds were said right (the test of the owner's recording, 2026-12-08)."""
import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps

SAMPLING_RATE = 16000
FRAME = SAMPLING_RATE // 100  # 10 ms
# Short silences inside a word (the closure of kk lasts 300-400 ms) must not end it: the speech parts are found with a
# short pause and joined into the words by the widest gaps (find_words)
PART_VAD = VadOptions(min_silence_duration_ms=60, speech_pad_ms=20, threshold=0.35)
# A speech part this short is a click or a breath, not a sound of a word
MIN_PART_SECONDS = 0.06
# The VAD often leaves out the noise of a final s: the s is looked for this far after the end of the word
TAIL_SECONDS = 0.35
# A frame is a part of an s when the energy above this frequency is more than half of all
S_FREQUENCY = 3500
# The formants: the speech resampled to twice this ceiling, as Praat does by default (5250 Hz lies between its
# ceilings for men, 5000, and women, 5500). The order 12 (Praat: 10) keeps F1 and F2 of o and u apart in the male
# voices: with 10 the merged peak was skipped and F3 taken for F2 in 4 of 5 male voices (stage 0, 2026-12-08)
FORMANT_CEILING = 5250
LPC_ORDER = 12
FORMANT_WINDOW = int(0.025 * SAMPLING_RATE)
# The vowel: the frames around the loudest one of the word
VOWEL_SECONDS = 0.04


def find_words(audio, count):
    """The words of a recording said with pauses: [(start, end)] in samples, or None when fewer speech parts than words
    were heard. Of more parts the widest gaps between them are the pauses between the words."""
    parts = [p for p in get_speech_timestamps(audio, PART_VAD)
             if p["end"] - p["start"] >= MIN_PART_SECONDS * SAMPLING_RATE]
    if len(parts) < count:
        return None
    gaps = sorted(range(len(parts) - 1), key=lambda i: parts[i + 1]["start"] - parts[i]["end"], reverse=True)
    words = []
    first = 0
    for last in sorted(gaps[:count - 1]) + [len(parts) - 1]:
        words.append((parts[first]["start"], parts[last]["end"]))
        first = last + 1
    return words


def frame_energy(samples):
    n = len(samples) // FRAME
    if n == 0:
        return np.zeros(0)
    return np.mean(samples[:n * FRAME].reshape(n, FRAME) ** 2, axis=1)


def longest_run(mask):
    best = run = 0
    for flag in mask:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def closure_ms(audio, start, end):
    """The longest quiet stretch inside the word: the closure of a stop (lugu 20 ms, luku 100 ms, lukku 220 ms in the
    owner's test). Quiet = below 10% of the loudest 10 ms of the word, from its first loud frame (30%) to its last
    frame above 10%: the vowel after a long closure may stay weak (kappi of the test peaked at 19%)."""
    energy = np.sqrt(frame_energy(audio[start:end]))
    if len(energy) == 0:
        return 0
    top = energy.max()
    loud = np.where(energy > 0.3 * top)[0]
    heard = np.where(energy > 0.1 * top)[0]
    if len(loud) == 0 or heard[-1] <= loud[0]:
        return 0
    inner = energy[loud[0]:heard[-1] + 1] < 0.1 * top
    return longest_run(inner) * 10


def s_ms(audio, start, end, limit):
    """The length of the last s of the word: the last run of frames whose energy above S_FREQUENCY is more than half of
    all; the run may go on after the end of the word up to the limit (the VAD leaves the s noise out)."""
    stop = min(limit, end + int(TAIL_SECONDS * SAMPLING_RATE))
    segment = audio[start:stop]
    n = len(segment) // FRAME
    if n == 0:
        return 0
    frames = segment[:n * FRAME].reshape(n, FRAME) * np.hanning(FRAME)
    spectrum = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    frequencies = np.fft.rfftfreq(FRAME, 1 / SAMPLING_RATE)
    total = spectrum.sum(axis=1) + 1e-12
    high = spectrum[:, frequencies > S_FREQUENCY].sum(axis=1)
    hiss = (high / total > 0.5) & (total > 1e-3 * total.max())
    # the last run of the hiss
    runs = []
    run = 0
    for flag in hiss:
        if flag:
            run += 1
        elif run:
            runs.append(run)
            run = 0
    if run:
        runs.append(run)
    return runs[-1] * 10 if runs else 0


def band_db(samples, low=700, high=4000):
    """The energy of 700-4000 Hz per 10 ms (25 ms windows), in dB, smoothed over 3 frames: a vowel is loud there, a
    nasal, a stop and a pause are weak (a lateral is not: tule - tulle shows no valley)."""
    count = (len(samples) - FORMANT_WINDOW) // FRAME + 1
    if count <= 0:
        return np.zeros(0)
    frames = np.stack([samples[i * FRAME:i * FRAME + FORMANT_WINDOW] for i in range(count)]) * np.hamming(FORMANT_WINDOW)
    spectrum = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    frequencies = np.fft.rfftfreq(FORMANT_WINDOW, 1 / SAMPLING_RATE)
    energy = spectrum[:, (frequencies >= low) & (frequencies <= high)].sum(axis=1)
    energy = np.convolve(energy, np.ones(3) / 3, mode="same")
    return 10 * np.log10(energy + 1e-12)


def syllable_ratio(audio, start, end):
    """The length of the first syllable to the second one of a word of two syllables, the measure of the Estonian
    quantity (sina about 0.5, sinna about 1.1 in the synthesized voices): the two vowels are the two highest peaks
    of band_db at least 100 ms apart, the consonant between them runs while the energy stays under the middle of the
    valley. None when the valley is shallower than 3 dB (a lateral, one syllable)."""
    db = band_db(audio[start:end])
    n = len(db)
    if n < 8:
        return None
    first = int(np.argmax(db))
    others = [i for i in range(n) if abs(i - first) >= 10]
    if not others:
        return None
    second = max(others, key=lambda i: db[i])
    a, b = sorted((first, second))
    valley = a + int(np.argmin(db[a:b + 1]))
    depth = min(db[a], db[b]) - db[valley]
    if depth < 3:
        return None
    level = db[valley] + depth / 2
    consonant_start = valley
    while consonant_start > a and db[consonant_start - 1] < level:
        consonant_start -= 1
    consonant_end = valley
    while consonant_end < b and db[consonant_end + 1] < level:
        consonant_end += 1
    left = a
    while left > 0 and db[left - 1] > db[a] - 10:
        left -= 1
    right = b
    while right < n - 1 and db[right + 1] > db[b] - 10:
        right += 1
    first_syllable = consonant_end + 1 - left
    second_syllable = right - consonant_end
    if first_syllable <= 0 or second_syllable <= 0:
        return None
    return round(first_syllable / second_syllable, 3)


def vowel_ms(audio, start, end):
    """The length of the loud vowel of a word: the frames of band_db within 10 dB of its peak, around the peak. The
    measure of the English pairs of length (full - fool) and of a voiced end (bat - bad, leaf - leave: the vowel before
    a voiced consonant is longer, 1.1-1.5 times in the 12 English voices of stage 0, 2026-12-12, 1.4-2 times in the
    owner's test recording). The length of the whole word does not show it: the voiceless consonant after the vowel
    takes the time back."""
    db = band_db(audio[start:end])
    if len(db) == 0:
        return 0
    peak = int(np.argmax(db))
    left = peak
    while left > 0 and db[left - 1] > db[peak] - 10:
        left -= 1
    right = peak
    while right < len(db) - 1 and db[right + 1] > db[peak] - 10:
        right += 1
    return (right - left + 1) * 10


def stress(audio, start, end):
    """The first syllable of a word of two louder than the second one: the dB of the vowel peak of the first syllable
    minus the one of the second, plus 20 to keep the measure positive (the words of a pair are compared by a ratio).
    REcord over reCORD, PREsent over preSENT: 1.2-2.5 times in 11 of 12 English voices (stage 0, 2026-12-12), yet not
    in the owner's test recording, where only DEsert over deSSERT came out (1.5, said wrong 0.95). None for a word of
    one syllable."""
    db = band_db(audio[start:end])
    n = len(db)
    if n < 8:
        return None
    first = int(np.argmax(db))
    others = [i for i in range(n) if abs(i - first) >= 10]
    if not others:
        return None
    second = max(others, key=lambda i: db[i])
    a, b = sorted((first, second))
    return round(max(float(db[a] - db[b]) + 20, 0.1), 2)


def resample(samples, rate):
    """Band-limited resampling by the FFT: enough for the 25 ms windows of the formants."""
    length = int(round(len(samples) * rate / SAMPLING_RATE))
    spectrum = np.fft.rfft(samples)
    keep = length // 2 + 1
    if keep <= len(spectrum):
        spectrum = spectrum[:keep]
    else:
        spectrum = np.concatenate([spectrum, np.zeros(keep - len(spectrum), dtype=complex)])
    return np.fft.irfft(spectrum, length) * length / len(samples)


def lpc(frame, order):
    """Linear prediction coefficients by the autocorrelation method (Levinson-Durbin)."""
    r = np.correlate(frame, frame, mode="full")[len(frame) - 1:len(frame) + order]
    if r[0] <= 0:
        return None
    a = np.zeros(order + 1)
    a[0] = 1.0
    error = r[0]
    for i in range(1, order + 1):
        k = -(r[i] + np.dot(a[1:i], r[i - 1:0:-1])) / error
        a[1:i + 1] = a[1:i + 1] + k * np.concatenate([a[i - 1:0:-1], [1.0]])
        error *= 1 - k * k
        if error <= 0:
            return None
    return a


def frame_formants(frame, rate):
    """F1 and F2 of a frame, or None: the roots of the LPC polynomial above 90 Hz with a bandwidth under 600 Hz."""
    emphasis = np.exp(-2 * np.pi * 50 / rate)
    frame = np.append(frame[0], frame[1:] - emphasis * frame[:-1]) * np.hamming(len(frame))
    a = lpc(frame, LPC_ORDER)
    if a is None:
        return None
    found = []
    for root in np.roots(a):
        if np.imag(root) <= 0:
            continue
        frequency = np.angle(root) * rate / (2 * np.pi)
        bandwidth = -np.log(np.abs(root)) * rate / np.pi
        if 90 < frequency < rate / 2 - 50 and bandwidth < 600:
            found.append(frequency)
    found.sort()
    return (found[0], found[1]) if len(found) >= 2 else None


def vowel_formants(audio, start, end):
    """F1 and F2 of the loudest vowel of the word: the median over the frames within VOWEL_SECONDS of its loudest
    10 ms (the first syllable is stressed in Estonian and its vowel is the loudest sound)."""
    segment = audio[start:end]
    energy = frame_energy(segment)
    if len(energy) == 0:
        return None
    peak = int(np.argmax(energy)) * FRAME + FRAME // 2
    half = int(VOWEL_SECONDS * SAMPLING_RATE)
    rate = 2 * FORMANT_CEILING
    window = int(FORMANT_WINDOW * rate / SAMPLING_RATE)
    piece = segment[max(0, peak - half - FORMANT_WINDOW // 2):peak + half + FORMANT_WINDOW // 2]
    if len(piece) < FORMANT_WINDOW:
        return None
    piece = resample(piece, rate)
    hop = int(0.01 * rate)
    f1, f2 = [], []
    for at in range(0, len(piece) - window + 1, hop):
        formants = frame_formants(piece[at:at + window], rate)
        if formants:
            f1.append(formants[0])
            f2.append(formants[1])
    if not f1:
        return None
    return int(np.median(f1)), int(np.median(f2))


def measure(audio, count):
    """The measures of the words of a recording: None when fewer than count words were heard."""
    words = find_words(audio, count)
    if words is None:
        return None
    result = []
    for i, (start, end) in enumerate(words):
        limit = words[i + 1][0] if i + 1 < len(words) else len(audio)
        formants = vowel_formants(audio, start, end)
        result.append({
            "start": round(start / SAMPLING_RATE, 3),
            "end": round(end / SAMPLING_RATE, 3),
            "ms": int((end - start) * 1000 / SAMPLING_RATE),
            "s_ms": s_ms(audio, start, end, limit),
            "closure_ms": closure_ms(audio, start, end),
            "syllables": syllable_ratio(audio, start, end),
            "f1": formants[0] if formants else None,
            "f2": formants[1] if formants else None,
            "vowel_ms": vowel_ms(audio, start, end),
            "stress": stress(audio, start, end),
        })
    return result
