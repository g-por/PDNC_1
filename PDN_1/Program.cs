using System;
using System.Diagnostics;
using System.Threading;

namespace LeftMatVecBlock
{
    //Модельні класи
    public sealed class Matrix
    {
        public int Rows { get; }
        public int Cols { get; }
        private readonly double[,] _data;

        public Matrix(int n, int m)
        {
            Rows = n; Cols = m;
            _data = new double[n, m];
        }

        public double this[int i, int j]
        {
            get => _data[i, j];
            set => _data[i, j] = value;
        }

        public static Matrix Random(int n, int m, int seed = 42)
        {
            var rnd = new Random(seed);
            var A = new Matrix(n, m);
            for (int i = 0; i < n; i++)
                for (int j = 0; j < m; j++)
                    A[i, j] = rnd.NextDouble() * 2 - 1; // [-1,1)
            return A;
        }
    }

    public sealed class Vector
    {
        public int Length { get; }
        private readonly double[] _data;

        public Vector(int n)
        {
            Length = n;
            _data = new double[n];
        }

        public double this[int i]
        {
            get => _data[i];
            set => _data[i] = value;
        }

        public double[] Data => _data;

        public static Vector Random(int n, int seed = 123)
        {
            var rnd = new Random(seed);
            var v = new Vector(n);
            for (int i = 0; i < n; i++)
                v[i] = rnd.NextDouble() * 2 - 1;
            return v;
        }
    }

    //Однопотокова реалізація
    public static class LeftMultiplySingle
    {
        // y = x^T * A => y[m], A[n x m], x[n]
        public static double[] Compute(Matrix A, Vector x)
        {
            if (A.Rows != x.Length)
                throw new ArgumentException("Dimension mismatch: A.Rows must equal x.Length");

            var y = new double[A.Cols];
            for (int i = 0; i < A.Rows; i++)
            {
                double coeff = x[i];
                for (int j = 0; j < A.Cols; j++)
                    y[j] += coeff * A[i, j];
            }
            return y;
        }
    }

    //Багатопотокова реалізація (явні потоки, блочний розподіл по рядках)
    public static class LeftMultiplyMulti
    {
        private sealed class Worker
        {
            private readonly Matrix _A;
            private readonly Vector _x;
            private readonly int _rowStart, _rowEnd;
            private readonly double[] _yLocal;

            public double[] YLocal => _yLocal;

            public Worker(Matrix A, Vector x, int rowStart, int rowEnd)
            {
                _A = A; _x = x; _rowStart = rowStart; _rowEnd = rowEnd;
                _yLocal = new double[A.Cols];
            }

            public void Run()
            {
                for (int i = _rowStart; i < _rowEnd; i++)
                {
                    double coeff = _x[i];
                    for (int j = 0; j < _A.Cols; j++)
                        _yLocal[j] += coeff * _A[i, j];
                }
            }
        }

        public static double[] Compute(Matrix A, Vector x, int threadCount)
        {
            if (A.Rows != x.Length)
                throw new ArgumentException("Dimension mismatch: A.Rows must equal x.Length");
            if (threadCount <= 0) threadCount = 1;

            var workers = new Worker[threadCount];
            var threads = new Thread[threadCount];

            // Розбиття рядків на T блоків
            int n = A.Rows;
            int block = n / threadCount;
            int rem = n % threadCount;

            int rowStart = 0;
            for (int t = 0; t < threadCount; t++)
            {
                int size = block + (t < rem ? 1 : 0);
                int rowEnd = rowStart + size;

                workers[t] = new Worker(A, x, rowStart, rowEnd);
                threads[t] = new Thread(workers[t].Run)
                {
                    IsBackground = true,
                    Name = $"worker-{t}"
                };
                rowStart = rowEnd;
            }

            // Запуск і Join
            for (int t = 0; t < threadCount; t++) threads[t].Start();
            for (int t = 0; t < threadCount; t++) threads[t].Join();

            // Редукція локальних підсумків у глобальний y 
            var y = new double[A.Cols];
            for (int t = 0; t < threadCount; t++)
            {
                var yLoc = workers[t].YLocal;
                for (int j = 0; j < y.Length; j++)
                    y[j] += yLoc[j];
            }
            return y;
        }
    }

    //Утиліти: перевірка точності, таймінг, запуск серій тестів
    public static class Bench
    {
        public static bool AlmostEqual(double[] a, double[] b, double eps = 1e-9)
        {
            if (a.Length != b.Length) return false;
            for (int i = 0; i < a.Length; i++)
                if (Math.Abs(a[i] - b[i]) > eps * (1.0 + Math.Max(Math.Abs(a[i]), Math.Abs(b[i]))))
                    return false;
            return true;
        }

        public static (TimeSpan single, TimeSpan multi, double speedup)
            Measure(Matrix A, Vector x, int threads, int warmupIters = 1, int iters = 3)
        {
            // warmup
            for (int w = 0; w < warmupIters; w++)
            {
                _ = LeftMultiplySingle.Compute(A, x);
                _ = LeftMultiplyMulti.Compute(A, x, threads);
            }

            // single
            var sw = Stopwatch.StartNew();
            double[] lastSingle = null!;
            for (int k = 0; k < iters; k++)
                lastSingle = LeftMultiplySingle.Compute(A, x);
            sw.Stop();
            var tSingle = TimeSpan.FromTicks(sw.ElapsedTicks / iters);

            // multi
            sw.Restart();
            double[] lastMulti = null!;
            for (int k = 0; k < iters; k++)
                lastMulti = LeftMultiplyMulti.Compute(A, x, threads);
            sw.Stop();
            var tMulti = TimeSpan.FromTicks(sw.ElapsedTicks / iters);

            // валідація
            if (!AlmostEqual(lastSingle, lastMulti))
                throw new Exception("Results mismatch between single and multi-thread versions.");

            var speedup = tSingle.TotalMilliseconds / tMulti.TotalMilliseconds;
            return (tSingle, tMulti, speedup);
        }
    }

    //Точка входу: параметри, прогін тестів, вивід speedup
    public static class Program
    {

        // dotnet run -- -n 4000 -m 1500 -t 4
 
        public static void Main(string[] args)
        {
            (int n, int m, int t) = ParseArgs(args);

            if (n > 0 && m > 0 && t > 0)
            {
                RunSingleCase(n, m, t);
            }
            else
            {
                // Дефолтний серійний прогін 
                var sizes = new (int n, int m)[] { (1000, 800), (2000, 1200), (4000, 1600) };
                var threadsList = new[] { 1, 2, 4, 8 };

                foreach (var (nn, mm) in sizes)
                {
                    Console.WriteLine($"\n=== Size n={nn}, m={mm} ===");
                    foreach (var tt in threadsList)
                    {
                        RunSingleCase(nn, mm, tt);
                    }
                }
            }
        }

        private static void RunSingleCase(int n, int m, int threads)
        {
            Console.WriteLine($"\nCase: n={n}, m={m}, threads={threads}");
            var A = Matrix.Random(n, m, seed: 1);
            var x = Vector.Random(n, seed: 2);

            var (tS, tM, sp) = Bench.Measure(A, x, threads, warmupIters: 1, iters: 3);
            Console.WriteLine($"Single-thread:  {tS.TotalMilliseconds,8:F1} ms");
            Console.WriteLine($"Multi-thread({threads}): {tM.TotalMilliseconds,8:F1} ms");
            Console.WriteLine($"Speedup = {sp:F2}x");
        }

        private static (int n, int m, int t) ParseArgs(string[] args)
        {
            int n = -1, m = -1, t = -1;
            for (int i = 0; i < args.Length; i++)
            {
                switch (args[i])
                {
                    case "-n":
                    case "--rows":
                        n = int.Parse(args[++i]); break;
                    case "-m":
                    case "--cols":
                        m = int.Parse(args[++i]); break;
                    case "-t":
                    case "--threads":
                        t = int.Parse(args[++i]); break;
                }
            }
            return (n, m, t);
        }
    }
}
