"""Create common numeric inputs. No holdout labels go into the fitting process."""

import gzip
import hashlib
import subprocess
import tarfile
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedGroupKFold

cache = Path("cache")
small = ["Bank", "Wine", "Spam", "Breast"]
large = ["Adult", "Housing", "HAR", "MNIST", "Cover"]


def fetch():
    cache.mkdir(exist_ok=True)
    uci = {
        2: "adult",
        31: "covertype",
        94: "spambase",
        186: "wine+quality",
        222: "bank+marketing",
        240: "human+activity+recognition+using+smartphones",
    }
    for line in Path("SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        p = Path(name)
        if not p.exists():
            if p.suffix == ".zip":
                url = f"https://archive.ics.uci.edu/static/public/{p.stem}/{uci[int(p.stem)]}.zip"
            elif p.suffix == ".gz":
                url = (
                    "https://storage.googleapis.com/cvdf-datasets/mnist/"
                    + p.name.replace("idx3", "idx3-ubyte").replace("idx1", "idx1-ubyte")
                )
            else:
                url = "https://ndownloader.figshare.com/files/5976036"
            subprocess.run(
                ["curl", "-fLsS", "--retry", "2", url, "-o", name], check=True
            )
        if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError(name)


def archive(k):
    return ZipFile(cache / f"{k}.zip")


def binary(k):
    if k == "Bank":
        z = ZipFile(BytesIO(archive(222).read("bank.zip")))
        d = pd.read_csv(z.open("bank.csv"), sep=";").drop(columns="duration")
        y = d.pop("y") == "yes"
    elif k == "Wine":
        d = pd.read_csv(archive(186).open("winequality-red.csv"), sep=";")
        y = d.pop("quality") >= 6
    elif k == "Spam":
        d = pd.read_csv(archive(94).open("spambase.data"), header=None)
        y = d.pop(57)
    else:
        d, y = load_breast_cancer(return_X_y=True, as_frame=True)
        y = 1 - y
    return d, y.to_numpy(int)


def sample(k, seed):
    rng = np.random.default_rng(seed)
    if k == "Adult":

        def read(test):
            d = pd.read_csv(
                archive(2).open("adult.test" if test else "adult.data"),
                skiprows=int(test),
                header=None,
                skipinitialspace=True,
            )
            d = d.sample(n=1000 if test else 3000, random_state=seed)
            return d, (d.pop(14).str.rstrip(".") == ">50K").to_numpy(int)

        return *read(False), *read(True)
    if k == "Housing":
        with tarfile.open(cache / "cal_housing.tgz") as h:
            d = pd.read_csv(
                h.extractfile("CaliforniaHousing/cal_housing.data"), header=None
            ).sample(n=4000, random_state=seed)
        y = d.pop(8).to_numpy() / 1e5
    elif k == "Cover":
        ix = np.sort(rng.choice(581012, 4000, replace=False))
        chunks = []
        i = 0
        with archive(31).open("covtype.data.gz") as f:
            for chunk in pd.read_csv(
                f, header=None, compression="gzip", chunksize=10000
            ):
                chunks.append(chunk.iloc[ix[(ix >= i) & (ix < i + len(chunk))] - i])
                i += len(chunk)
        d = pd.concat(chunks).sample(frac=1, random_state=seed)
        y = d.pop(54).to_numpy() - 1
    elif k == "HAR":
        z = ZipFile(BytesIO(archive(240).read("UCI HAR Dataset.zip")))

        def read(part, n):
            def data(a):
                return np.loadtxt(z.open(f"UCI HAR Dataset/{part}/{a}_{part}.txt"))

            y = data("y").astype(int) - 1
            ix = rng.choice(len(y), n, replace=False)
            return pd.DataFrame(data("X")[ix, :40].round(6)), y[ix]

        return *read("train", 1500), *read("test", 750)
    else:

        def read(part, n):
            def data(a, off):
                return np.frombuffer(
                    gzip.decompress((cache / f"{part}-{a}.gz").read_bytes()),
                    dtype="u1",
                    offset=off,
                )

            y = data("labels-idx1", 8)
            ix = rng.choice(len(y), n, replace=False)
            pixels = data("images-idx3", 16).reshape(-1, 7, 4, 7, 4)[ix].sum((2, 4))
            return pd.DataFrame(pixels.reshape(n, -1)), y[ix]

        return *read("train", 1500), *read("t10k", 750)
    return d.iloc[:-1000], y[:-1000], d.iloc[-1000:], y[-1000:]


def write(k, f, d, y, u, t):
    d = pd.get_dummies(d, dtype=float)
    u = pd.get_dummies(u, dtype=float).reindex(columns=d.columns, fill_value=0)
    for frame in [d, u]:
        frame.columns = [f"x{i}" for i in range(len(frame.columns))]
    # Independently check overlap after preprocessing, including sampled datasets.
    train_keys = pd.util.hash_pandas_object(d, index=False)
    test_keys = pd.util.hash_pandas_object(u, index=False)
    assert not set(train_keys) & set(test_keys)
    out = cache / f"{k}{f}"
    out.mkdir(exist_ok=True)
    d.assign(target=y).to_csv(out / "train.csv", index=False)
    u.to_csv(out / "test.csv", index=False)
    np.savetxt(out / "truth.txt", t, fmt="%s")
    print(k, f, d.shape, u.shape, flush=True)


if __name__ == "__main__":
    fetch()
    for k in small:
        d, y = binary(k)
        g = pd.util.hash_pandas_object(d, index=False)
        for f, (a, b) in enumerate(
            StratifiedGroupKFold(5, shuffle=True, random_state=71).split(d, y, g)
        ):
            assert not set(g.iloc[a]) & set(g.iloc[b])
            write(k, f, d.iloc[a], y[a], d.iloc[b], y[b])
    for k in large:
        for f in range(2):
            write(k, f, *sample(k, 71 + f))
