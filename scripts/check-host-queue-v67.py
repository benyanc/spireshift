"""Check of game build v67's queue, taken from the built sources of v66 and v67.

    uv run --no-sync python -B scripts/check-host-queue-v67.py
The host's queue class is cut out of each build's source and compiled into a small
program (in a temporary folder, removed afterwards). No game is started.
1. One thread: random nested posts and drains must run in the same order on both builds.
2. Two threads: one posts while the other drains. v67 must run every step exactly once.
   v66 is expected to fail here ("Queue empty"), which shows that the check sees the fault.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path.cwd()
SOURCE = "artifacts/entity-learning/game-build-{}/candidate/src/Sts2Headless/RunSimulator.cs"
PROJECT = """<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup>
<OutputType>Exe</OutputType><TargetFramework>net9.0</TargetFramework>
<Nullable>enable</Nullable><ImplicitUsings>enable</ImplicitUsings>
</PropertyGroup></Project>"""
PROGRAM = """
using System.Text.Json;
var trace = new List<int>();
var one = new InlineSynchronizationContext();
for (int seed = 0; seed < 2000; seed++)
{
    var random = new Random(seed); int made = 0;
    void Step(int depth)
    {
        int id = made++; trace.Add(id);
        for (int k = random.Next(4); k > 0 && depth < 5; k--)
            if (random.Next(5) == 0) one.Pump();
            else one.Post(_ => Step(depth + 1), null);
        trace.Add(-id);
    }
    for (int k = 0; k < 3; k++)
    {
        one.Post(_ => Step(0), null);
        if (random.Next(2) == 0) one.Pump();
    }
    one.Pump(); one.Reset(); trace.Add(int.MaxValue);
}
var bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(
    System.Runtime.InteropServices.CollectionsMarshal.AsSpan(trace));
var order = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(bytes));

const int Rounds = 300, Steps = 2000;
int bad = 0; var errors = new Dictionary<string, int>();
for (int round = 0; round < Rounds; round++)
{
    var two = new InlineSynchronizationContext();
    var ran = new int[2 * Steps]; bool posting = true; var gate = new Barrier(2);
    void Note(Exception e)
    {
        lock (errors) errors[e.Message] = errors.GetValueOrDefault(e.Message) + 1;
    }
    var poster = new Thread(() =>
    {
        gate.SignalAndWait();
        for (int i = 0; i < Steps; i++)
        {
            int at = 2 * i;
            try
            {
                two.Post(_ =>
                {
                    Interlocked.Increment(ref ran[at]);
                    two.Post(_ => Interlocked.Increment(ref ran[at + 1]), null);
                }, null);
            }
            catch (Exception e) { Note(e); }
        }
        Volatile.Write(ref posting, false);
    });
    poster.Start(); gate.SignalAndWait();
    while (Volatile.Read(ref posting)) try { two.Pump(); } catch (Exception e) { Note(e); }
    poster.Join();
    try { two.Pump(); } catch (Exception e) { Note(e); }
    if (ran.Any(n => n != 1)) bad++;
}
Console.WriteLine(JsonSerializer.Serialize(new {
    order, steps = trace.Count, rounds = Rounds,
    rounds_with_lost_or_repeated_steps = bad, errors }));
"""


def queue_class(build: str) -> str:
    text = (ROOT / SOURCE.format(build)).read_text()
    found = re.search(
        r"^internal class InlineSynchronizationContext.*?^}\n", text, re.MULTILINE | re.DOTALL
    )
    if found is None:
        raise ValueError("The host's queue class is not where it was")
    return found[0]


def main() -> None:
    results = {}
    folder = Path(tempfile.mkdtemp(prefix="host-queue-"))
    try:
        for build in ("v66", "v67"):
            area = folder / build
            area.mkdir()
            (area / "Check.csproj").write_text(PROJECT)
            (area / "Queue.cs").write_text(queue_class(build))
            (area / "Program.cs").write_text(PROGRAM)
            done = subprocess.run(
                ["dotnet", "run", "-c", "Release", "--project", str(area)],
                capture_output=True,
                text=True,
                timeout=240,
                env={**os.environ, "DOTNET_ROLL_FORWARD": "Major"},
                check=False,
            )
            if done.returncode:
                raise ValueError(f"{build}: {(done.stdout + done.stderr)[-1500:]}")
            results[build] = json.loads(done.stdout.strip().splitlines()[-1])
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    print(json.dumps(results, indent=1))
    old, new = results["v66"], results["v67"]
    if new["order"] != old["order"]:
        raise SystemExit("The order on one thread changed")
    if new["errors"] or new["rounds_with_lost_or_repeated_steps"]:
        raise SystemExit("v67 lost, repeated or failed a step")
    if not old["errors"] and not old["rounds_with_lost_or_repeated_steps"]:
        raise SystemExit("The check did not show v66's fault, so it proves nothing about v67")
    print("ok")


if __name__ == "__main__":
    main()
