using System;
using System.Numerics;
using MathNet.Numerics.IntegralTransforms;

namespace NoteDetectionEngine
{
    /// <summary>
    /// UI-agnostic, cross-platform note detection engine.
    /// Feed it mono float buffers and a sample rate; subscribe to events.
    /// No NAudio or console output here — platform-specific capture lives outside this class.
    /// </summary>
    public sealed class NoteDetectorEngine
    {
        // --- Defaults / Config ---
        private const int DEFAULT_FFT_SIZE = 1024;   // ~23 ms @ 44.1k -> fast guess
        private const int DEFAULT_YIN_SIZE = 4096;   // ~93 ms @ 44.1k -> stable confirm
        private const int DEFAULT_RING_CAP = 16384;  // ~200 ms @ 44.1k

        private static readonly string[] NoteNames =
        { "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" };

        /// <summary>FFT window size used for the fast guess stage.</summary>
        public int FftSize { get; }
        /// <summary>YIN buffer size used for confirmation.</summary>
        public int YinSize { get; }
        /// <summary>RMS threshold to open the play gate.</summary>
        public float StartRms { get; set; } = 0.006f;
        /// <summary>RMS threshold to close the play gate.</summary>
        public float StopRms { get; set; } = 0.003f;
        /// <summary>How often diagnostics events are emitted. Set to TimeSpan.Zero to disable.</summary>
        public TimeSpan LogEvery { get; set; } = TimeSpan.FromMilliseconds(300);

        private readonly YinPitchDetector _yin;
        private readonly FastFftPitchDetector _fft;
        private readonly FloatRingBuffer _ring;

        // State
        private bool _isPlaying;
        private DateTime _playingSinceUtc;
        private bool _hasFast;
        private bool _confirmed;
        private float _currentHz = -1f;
        private string _currentNote = string.Empty;
        private DateTime _lastLogUtc;
        private int _callbacks;

        public NoteDetectorEngine(int? fftSize = null, int? yinSize = null, int? ringCapacity = null)
        {
            FftSize = fftSize ?? DEFAULT_FFT_SIZE;
            YinSize = yinSize ?? DEFAULT_YIN_SIZE;
            _ring = new FloatRingBuffer(ringCapacity ?? DEFAULT_RING_CAP);
            _yin = new YinPitchDetector(YinSize, 0.15f);
            _fft = new FastFftPitchDetector(FftSize);
        }

        /// <summary>Snapshot of the current engine state.</summary>
        public NoteDetectionState State => new()
        {
            IsPlaying = _isPlaying,
            CurrentNote = _currentNote,
            CurrentHz = _currentHz,
            HasFast = _hasFast,
            Confirmed = _confirmed
        };

        /// <summary>Raised when a fast FFT-based guess is available.</summary>
        public event EventHandler<NoteDetectedEventArgs>? FastGuessDetected;
        /// <summary>Raised when the note is confirmed via YIN.</summary>
        public event EventHandler<NoteDetectedEventArgs>? NoteConfirmed;
        /// <summary>Periodic diagnostics (RMS, ring availability, etc.).</summary>
        public event EventHandler<DiagnosticsEventArgs>? Diagnostics;

        /// <summary>Reset internal state and buffers.</summary>
        public void Reset()
        {
            _ring.Clear();
            _isPlaying = false;
            _playingSinceUtc = default;
            _hasFast = false;
            _confirmed = false;
            _currentHz = -1f;
            _currentNote = string.Empty;
            _lastLogUtc = default;
            _callbacks = 0;
        }

        /// <summary>
        /// Push a block of mono samples (float in [-1,1]) and the associated sample rate.
        /// Call this from your platform audio callback. Not thread-safe; call from one thread.
        /// </summary>
        public void ProcessSamples(ReadOnlySpan<float> samples, int sampleRate, string? backend = null)
        {
            if (samples.Length <= 0) return;

            _callbacks++;
            _ring.Write(samples);

            float rms = Rms(samples);

            // Gate with hysteresis
            if (!_isPlaying)
            {
                if (rms >= StartRms)
                {
                    _isPlaying = true;
                    _playingSinceUtc = DateTime.UtcNow;
                    _hasFast = false;
                    _confirmed = false;
                    _currentHz = -1f;
                    _currentNote = string.Empty;
                }
                else
                {
                    MaybeEmitDiagnostics(rms, backend);
                    return;
                }
            }
            else
            {
                if (rms < StopRms)
                {
                    _isPlaying = false;
                    _hasFast = false;
                    _confirmed = false;
                    _currentHz = -1f;
                    _currentNote = string.Empty;
                    MaybeEmitDiagnostics(rms, backend);
                    return;
                }
            }

            // 1) FAST GUESS via FFT
            if (!_hasFast && _ring.Available >= FftSize)
            {
                var window = _ring.ReadLast(FftSize);
                float fFast = _fft.GuessFundamentalHz(window, sampleRate);
                if (fFast > 0)
                {
                    _currentHz = fFast;
                    _currentNote = FrequencyToNoteName(fFast);
                    _hasFast = true;
                    FastGuessDetected?.Invoke(this, new NoteDetectedEventArgs(_currentNote, fFast, false, backend, DateTimeOffset.UtcNow));
                }
            }

            // 2) CONFIRM via YIN (after ~90ms)
            if (_hasFast && !_confirmed && (DateTime.UtcNow - _playingSinceUtc).TotalMilliseconds > 90 && _ring.Available >= YinSize)
            {
                var longWindow = _ring.ReadLast(YinSize);

                // Light low-pass before YIN (keeps fundamentals)
                LowPassFilter(longWindow, 800, sampleRate);

                float fYin = _yin.GetPitch(longWindow, sampleRate);
                if (fYin > 0)
                {
                    float corrected = AlignWithHarmonicFamily(_currentHz, fYin);
                    string note = FrequencyToNoteName(corrected);

                    // Update if meaningfully different (>3%)
                    if (_currentHz > 0 && Math.Abs(corrected - _currentHz) / _currentHz > 0.03f)
                    {
                        _currentHz = corrected;
                        _currentNote = note;
                    }

                    _confirmed = true;
                    NoteConfirmed?.Invoke(this, new NoteDetectedEventArgs(_currentNote, _currentHz, true, backend, DateTimeOffset.UtcNow));
                }
            }

            MaybeEmitDiagnostics(rms, backend);
        }

        private void MaybeEmitDiagnostics(float rms, string? backend)
        {
            if (LogEvery <= TimeSpan.Zero) return;
            var now = DateTime.UtcNow;
            if (now - _lastLogUtc > LogEvery)
            {
                Diagnostics?.Invoke(this, new DiagnosticsEventArgs(rms, _isPlaying, _callbacks, _ring.Available, backend));
                _lastLogUtc = now;
            }
        }

        // --- Helpers ---
        private static float AlignWithHarmonicFamily(float fFast, float fYin)
        {
            if (fFast <= 0) return fYin;
            if (Math.Abs(fYin - fFast) / Math.Max(fFast, 1e-6f) < 0.04f) return fYin; // within 4%

            if (Math.Abs(fFast - 2 * fYin) / fFast < 0.05f) return fYin; // FFT was 2nd harmonic
            if (Math.Abs(fFast - 3 * fYin) / fFast < 0.05f) return fYin; // FFT was 3rd harmonic

            if (Math.Abs(2 * fFast - fYin) / fYin < 0.05f) return fYin / 2f; // YIN 2x
            if (Math.Abs(3 * fFast - fYin) / fYin < 0.05f) return fYin / 3f; // YIN 3x

            if (fYin >= 40 && fYin <= 400) return fYin; // plausible bass fundamental

            return fFast; // fallback
        }

        private static float Rms(ReadOnlySpan<float> buffer)
        {
            double sum = 0;
            for (int i = 0; i < buffer.Length; i++) sum += buffer[i] * buffer[i];
            return (float)Math.Sqrt(sum / Math.Max(buffer.Length, 1));
        }

        private static void LowPassFilter(float[] buffer, double cutoff, int sampleRate)
        {
            // One-pole IIR low-pass
            double rc = 1.0 / (cutoff * 2 * Math.PI);
            double dt = 1.0 / sampleRate;
            double alpha = dt / (rc + dt);
            float prev = buffer[0];
            for (int i = 1; i < buffer.Length; i++)
            {
                prev = (float)(prev + alpha * (buffer[i] - prev));
                buffer[i] = prev;
            }
        }

        public static string FrequencyToNoteName(float freq)
        {
            double midi = 69 + 12 * Math.Log2(freq / 440.0);
            int roundedMidi = (int)Math.Round(midi);
            string name = NoteNames[(roundedMidi % 12 + 12) % 12]; // safe modulo
            int octave = (roundedMidi / 12) - 1;
            return $"{name}{octave}";
        }
    }

    // --- Event payloads / state ---
    public sealed record NoteDetectedEventArgs(string Note, float Frequency, bool Confirmed, string? Backend, DateTimeOffset Timestamp);

    public sealed record DiagnosticsEventArgs(float Rms, bool IsPlaying, int Callbacks, int RingAvailable, string? Backend);

    public sealed class NoteDetectionState
    {
        public bool IsPlaying { get; init; }
        public string? CurrentNote { get; init; }
        public float CurrentHz { get; init; }
        public bool HasFast { get; init; }
        public bool Confirmed { get; init; }
    }

    // ----------------------- Fast FFT pitch (quick guess) -----------------------
    internal sealed class FastFftPitchDetector
    {
        private readonly int _fftSize;
        private readonly double[] _hann;

        public FastFftPitchDetector(int fftSize)
        {
            _fftSize = fftSize;
            _hann = BuildHann(fftSize);
        }

        public float GuessFundamentalHz(float[] mono, int sampleRate)
        {
            if (mono.Length < _fftSize) return -1f;

            // Take the last N samples
            var start = mono.Length - _fftSize;
            var complex = new Complex[_fftSize];
            for (int i = 0; i < _fftSize; i++)
            {
                double w = _hann[i];
                complex[i] = new Complex(mono[start + i] * w, 0.0);
            }

            Fourier.Forward(complex, FourierOptions.Matlab);

            // Magnitude spectrum (ignore DC and very low bins)
            int minBin = Math.Max(2, (int)Math.Floor(70.0 / sampleRate * _fftSize));  // ~70 Hz
            int maxBin = Math.Min(_fftSize / 2 - 2, (int)Math.Ceiling(2000.0 / sampleRate * _fftSize));
            if (maxBin <= minBin) return -1f;

            // Find peak bin (with quadratic interpolation)
            int kPeak = minBin;
            double magPeak = 0;
            double[] mags = new double[_fftSize / 2];
            for (int k = minBin; k <= maxBin; k++)
            {
                double m = complex[k].Magnitude;
                mags[k] = m;
                if (m > magPeak) { magPeak = m; kPeak = k; }
            }
            if (magPeak <= 0) return -1f;

            // Quadratic interpolation around peak
            double k0 = kPeak;
            if (kPeak > minBin && kPeak < maxBin)
            {
                double m1 = mags[kPeak - 1];
                double m2 = mags[kPeak];
                double m3 = mags[kPeak + 1];
                double denom = (m1 - 2 * m2 + m3);
                if (Math.Abs(denom) > 1e-9)
                {
                    double delta = 0.5 * (m1 - m3) / denom;
                    k0 = kPeak + delta;
                }
            }
            double fPeak = k0 * sampleRate / (double)_fftSize;

            // Try to infer the fundamental by checking /2 or /3 bins
            double f0 = fPeak;
            // Check /2
            if (fPeak > 90)
            {
                int kHalf = (int)Math.Round(k0 / 2.0);
                if (kHalf >= minBin && kHalf <= maxBin)
                {
                    double mHalf = mags[kHalf];
                    if (mHalf > 0.25 * magPeak && (fPeak / 2.0) >= 40) f0 = fPeak / 2.0;
                }
            }
            // Check /3
            if (f0 > 140) // only if still high after /2
            {
                int kThird = (int)Math.Round(k0 / 3.0);
                if (kThird >= minBin && kThird <= maxBin)
                {
                    double mThird = mags[kThird];
                    if (mThird > 0.25 * magPeak && (fPeak / 3.0) >= 40) f0 = fPeak / 3.0;
                }
            }

            // Keep within a plausible range
            if (f0 < 35 || f0 > 1200) return -1f; // sanity
            return (float)f0;
        }

        private static double[] BuildHann(int n)
        {
            var w = new double[n];
            for (int i = 0; i < n; i++)
                w[i] = 0.5 * (1 - Math.Cos(2 * Math.PI * i / (n - 1)));
            return w;
        }
    }

    // ----------------------- Simple float ring buffer -----------------------
    internal sealed class FloatRingBuffer
    {
        private readonly float[] _buf;
        private int _write;
        private int _available;

        public FloatRingBuffer(int capacity)
        {
            _buf = new float[capacity];
            _write = 0;
            _available = 0;
        }

        public int Capacity => _buf.Length;
        public int Available => _available;

        public void Write(ReadOnlySpan<float> data)
        {
            int n = data.Length;
            if (n <= 0) return;

            if (n >= _buf.Length)
            {
                // Keep only the last capacity samples
                data.Slice(n - _buf.Length, _buf.Length).CopyTo(_buf);
                _write = 0;
                _available = _buf.Length;
                return;
            }

            int right = Math.Min(n, _buf.Length - _write);
            data.Slice(0, right).CopyTo(_buf.AsSpan(_write, right));
            if (n > right)
                data.Slice(right, n - right).CopyTo(_buf.AsSpan(0, n - right));

            _write = (_write + n) % _buf.Length;
            _available = Math.Min(_available + n, _buf.Length);
        }

        public float[] ReadLast(int n)
        {
            n = Math.Min(n, _available);
            var outArr = new float[n];
            int start = (_write - n + _buf.Length) % _buf.Length;
            int right = Math.Min(n, _buf.Length - start);
            Array.Copy(_buf, start, outArr, 0, right);
            if (n > right)
                Array.Copy(_buf, 0, outArr, right, n - right);
            return outArr;
        }

        public void Clear()
        {
            Array.Clear(_buf, 0, _buf.Length);
            _write = 0;
            _available = 0;
        }
    }

    // ----------------------- YIN Pitch Detector -----------------------
    public sealed class YinPitchDetector
    {
        private readonly int bufferSize;
        private readonly float threshold;
        private readonly float[] difference;
        private readonly float[] cumulativeMeanNormalizedDifference;

        public YinPitchDetector(int bufferSize, float threshold = 0.15f)
        {
            this.bufferSize = bufferSize;
            this.threshold = threshold;
            difference = new float[bufferSize / 2];
            cumulativeMeanNormalizedDifference = new float[bufferSize / 2];
        }

        public float GetPitch(float[] buffer, int sampleRate)
        {
            if (buffer.Length < bufferSize)
                throw new ArgumentException($"Buffer length {buffer.Length} < required {bufferSize}");

            // Step 1: Difference function
            for (int tau = 0; tau < difference.Length; tau++)
            {
                double sum = 0;
                for (int i = 0; i < difference.Length; i++)
                {
                    double delta = buffer[i] - buffer[i + tau];
                    sum += delta * delta;
                }
                difference[tau] = (float)sum;
            }

            // Step 2: Cumulative mean normalized difference
            cumulativeMeanNormalizedDifference[0] = 1;
            float runningSum = 0;
            for (int tau = 1; tau < difference.Length; tau++)
            {
                runningSum += difference[tau];
                cumulativeMeanNormalizedDifference[tau] =
                    difference[tau] * tau / Math.Max(runningSum, 1e-12f);
            }

            // Step 3: Absolute threshold
            int tauEstimate = -1;
            for (int tau = 2; tau < difference.Length; tau++)
            {
                if (cumulativeMeanNormalizedDifference[tau] < threshold)
                {
                    while (tau + 1 < difference.Length &&
                           cumulativeMeanNormalizedDifference[tau + 1] <
                           cumulativeMeanNormalizedDifference[tau])
                    {
                        tau++;
                    }
                    tauEstimate = tau;
                    break;
                }
            }

            if (tauEstimate == -1) return -1;

            // Step 4: Parabolic interpolation
            float betterTau;
            if (tauEstimate > 0 && tauEstimate < difference.Length - 1)
            {
                float s0 = cumulativeMeanNormalizedDifference[tauEstimate - 1];
                float s1 = cumulativeMeanNormalizedDifference[tauEstimate];
                float s2 = cumulativeMeanNormalizedDifference[tauEstimate + 1];
                float denom = 2 * (2 * s1 - s2 - s0);
                betterTau = tauEstimate + ((s2 - s0) / Math.Max(denom, 1e-12f));
            }
            else
            {
                betterTau = tauEstimate;
            }

            return sampleRate / betterTau;
        }
    }
}
