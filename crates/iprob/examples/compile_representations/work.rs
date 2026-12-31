//! Limits, counters and tripwires. Every stage gets a [`Work`] and asks it before it makes a table
//! or starts a loop, so a refusal comes before the memory or the time is spent.
//!
//! | what | who calls it | what it stops |
//! |---|---|---|
//! | [`Work::table`] | whoever makes a table over a few wires | a table with too many numbers |
//! | [`Work::read`] | whoever goes through the rows of a table | a loop that is too long, also one that needs no memory |
//! | [`Work::joint`] | whoever goes through the points of a whole model | everything outside the tiny oracles |
//! | [`Work::record`] | whoever writes or reads a record | a record that is too long |
//! | [`Heap`] | nobody, it sees every allocation | nothing. It counts, also inside the library |
//!
//! A refusal has one of the codes of [`crate::plan::Code`]:
//!
//! | code | means here |
//! |---|---|
//! | `too_large` | a table, the memory or the record would be over a limit |
//! | `too_long` | too many numbers read, operations or bits, or points of the whole model |
//! | `unsupported` | it makes sense, and this program cannot do it |
//! | `malformed`, `unknown_output` | the model or the question makes no sense |
//!
//! A certificate that is wrong is no refusal but [`crate::verify::Verdict::Rejected`], and a process
//! that was stopped from outside is `timed_out` in [`crate::runner::Status`]. These stay apart.

use crate::plan::{refuse, Code, Limits, Outcome, Size};
use serde::{Deserialize, Serialize};
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

// ------------------------------------------------------------------ limits

/// What one process may do. `plan` holds for each run of the old planner.
#[derive(Clone, Debug)]
pub struct Caps {
    /// Numbers in one table.
    pub cells: usize,
    /// Numbers in the rows that are gone through, all stages together.
    pub numbers: u64,
    /// Bytes of a record as text.
    pub record: usize,
    /// Points of a whole model that may be visited. It is 0 everywhere but in the tiny oracles.
    pub assignments: u64,
    pub plan: Limits,
}

impl Default for Caps {
    fn default() -> Self {
        Self { cells: iprob::arrow::MAX_ENTRIES, numbers: 500_000_000, record: 64 << 20, assignments: 0, plan: Limits::default() }
    }
}

impl Caps {
    /// For the oracles, and for nothing else.
    pub fn tiny() -> Self {
        Self { assignments: 1 << 16, ..Self::default() }
    }
}

// ------------------------------------------------------------------ counters

/// The parts of a measurement. `Oracle` is for references, which are no part of the compiler.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Generate,
    Parse,
    /// Finding the maps, and making the reduced tables.
    Discover,
    /// The old planner, on the model as given or on the reduced one.
    Plan,
    Execute,
    Write,
    Check,
    Oracle,
}

/// What one stage did. A counter that this machine does not have, or that nobody in this stage has kept, is `null` and never
/// 0. The old planner, the old checker and the direct ways do not keep `rows`, `numbers` and `largest_table`: what they did is in
/// the operations next to the stages, and [`Heap`] sees their tables.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Counts {
    /// The most numbers in one table that was asked for with [`Work::table`].
    pub largest_table: Option<u64>,
    /// Rows of small tables that were gone through, and the numbers in them.
    pub rows: Option<u64>,
    pub numbers: Option<u64>,
    /// Points of a whole model, by [`Work::joint`]. Nothing outside the oracles asks for any, and then this is 0. It sees only code that
    /// asks: the attempt `endless` goes through 62,500,000 points and has 0 here. What stops such code are the other limits.
    pub assignments: u64,
    /// The longest top or bottom of a fraction that was seen.
    pub bits: Option<u64>,
    pub record_bytes: u64,
    pub wall_ns: u64,
    pub cpu_ns: Option<u64>,
    /// The most bytes in use at one time, all of the process, and the largest single allocation.
    /// Only if [`Heap::watch`] was called at the start.
    pub live_bytes: Option<u64>,
    pub largest_allocation: Option<u64>,
    /// The most memory the process has had so far. It never goes down from stage to stage.
    pub peak_kib: Option<u64>,
}

/// Goes through all stages of one measurement.
#[derive(Debug)]
pub struct Work {
    pub caps: Caps,
    /// Look at the clock and at the memory. That takes about as long as a short answer.
    watch: bool,
    now: Stage,
    pub stages: BTreeMap<Stage, Counts>,
}

impl Work {
    pub fn new(caps: Caps) -> Self {
        Self { caps, watch: true, now: Stage::Generate, stages: BTreeMap::new() }
    }

    /// With the limits and without clock, for work inside of a stage that somebody else times.
    pub fn inside(caps: Caps) -> Self {
        Self { watch: false, ..Self::new(caps) }
    }

    fn at(&mut self) -> &mut Counts {
        self.stages.entry(self.now).or_default()
    }

    /// Do one stage and take its time and memory. Stages come one after the other and never inside
    /// each other. The same stage twice adds up.
    pub fn stage<T>(&mut self, stage: Stage, work: impl FnOnce(&mut Self) -> Outcome<T>) -> Outcome<T> {
        self.now = stage;
        if !self.watch {
            return work(self);
        }
        Heap::restart();
        let (cpu, wall) = (cpu_ns(), Instant::now());
        let done = work(self);
        let wall = wall.elapsed().as_nanos() as u64;
        let cpu = cpu.zip(cpu_ns()).map(|(a, b)| b - a);
        let (live, largest) = Heap::seen();
        let counts = self.at();
        counts.wall_ns += wall;
        counts.cpu_ns = cpu.map(|c| c + counts.cpu_ns.unwrap_or(0));
        counts.live_bytes = counts.live_bytes.max(live);
        counts.largest_allocation = counts.largest_allocation.max(largest);
        counts.peak_kib = peak_kib();
        done
    }

    /// Ask before a table over wires of these sizes is made. Gives how many numbers it has.
    pub fn table(&mut self, sizes: impl IntoIterator<Item = usize>) -> Outcome<usize> {
        let cells = Size::product(sizes);
        match cells.small().filter(|&n| n <= self.caps.cells) {
            Some(n) => {
                let counts = self.at();
                counts.largest_table = counts.largest_table.max(Some(n as u64));
                Ok(n)
            }
            None => refuse(Code::TooLarge, format!("this needs a table of {cells} numbers; the limit is {}", self.caps.cells)),
        }
    }

    /// Say before a loop how many rows it is going to read, and how many numbers each has.
    pub fn read(&mut self, rows: usize, wide: usize) -> Outcome<()> {
        let counts = self.at();
        counts.rows = Some(counts.rows.unwrap_or(0) + rows as u64);
        counts.numbers = Some(counts.numbers.unwrap_or(0).saturating_add((rows as u64).saturating_mul(wide as u64)));
        if self.numbers() > self.caps.numbers {
            return refuse(Code::TooLong, format!("this reads more than {} numbers", self.caps.numbers));
        }
        Ok(())
    }

    /// The numbers that were read so far in all stages.
    pub fn numbers(&self) -> u64 {
        self.stages.values().filter_map(|c| c.numbers).fold(0, u64::saturating_add)
    }

    /// Say before going through the points of a whole model how many there are. Only the oracles
    /// have a limit above 0.
    pub fn joint(&mut self, points: &Size) -> Outcome<()> {
        let before = self.at().assignments;
        match points.small().map(|n| before + n as u64).filter(|&n| n <= self.caps.assignments) {
            Some(all) => {
                self.at().assignments = all;
                Ok(())
            }
            None => refuse(Code::TooLong, format!("this goes through {points} points of the whole model; the limit here is {}", self.caps.assignments)),
        }
    }

    pub fn record(&mut self, bytes: usize) -> Outcome<()> {
        let counts = self.at();
        counts.record_bytes = counts.record_bytes.max(bytes as u64);
        if bytes > self.caps.record {
            return refuse(Code::TooLarge, format!("the record is longer than {} bytes", self.caps.record));
        }
        Ok(())
    }

    pub fn bits(&mut self, longest: u64) {
        let counts = self.at();
        counts.bits = counts.bits.max(Some(longest));
    }

    /// Points of the whole model that were visited, in all stages but the oracle.
    pub fn visited(&self) -> u64 {
        self.stages.iter().filter(|(stage, _)| **stage != Stage::Oracle).map(|(_, c)| c.assignments).sum()
    }
}

/// The time this thread has been running, where Linux says so. That number is brought up to date only
/// now and then, and when the thread steps aside.
fn cpu_ns() -> Option<u64> {
    std::thread::yield_now();
    std::fs::read_to_string("/proc/thread-self/schedstat").ok()?.split_whitespace().next()?.parse().ok()
}

fn peak_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status.lines().find_map(|line| line.strip_prefix("VmHWM:"))?.split_whitespace().next()?.parse().ok()
}

// ------------------------------------------------------------------ every allocation

/// The allocator of the system, which also counts if it was told to. A table that some part of the
/// library makes without asking a [`Work`] is seen here.
pub struct Heap;

static WATCHED: AtomicBool = AtomicBool::new(false);
static LIVE: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);
static LARGEST: AtomicUsize = AtomicUsize::new(0);

impl Heap {
    /// Count from here on. Call it first thing in a process that is counted and not timed.
    pub fn watch() {
        WATCHED.store(true, Relaxed);
    }

    fn restart() {
        MOST.store(LIVE.load(Relaxed), Relaxed);
        LARGEST.store(0, Relaxed);
    }

    fn seen() -> (Option<u64>, Option<u64>) {
        let get = |n: &AtomicUsize| WATCHED.load(Relaxed).then(|| n.load(Relaxed) as u64);
        (get(&MOST), get(&LARGEST))
    }

    fn more(bytes: usize) {
        if WATCHED.load(Relaxed) {
            MOST.fetch_max(LIVE.fetch_add(bytes, Relaxed) + bytes, Relaxed);
            LARGEST.fetch_max(bytes, Relaxed);
        }
    }

    fn less(bytes: usize) {
        if WATCHED.load(Relaxed) {
            // what was there before the watch began was not counted
            LIVE.fetch_sub(bytes.min(LIVE.load(Relaxed)), Relaxed);
        }
    }
}

// SAFETY: every call goes to the system allocator as it came. The counting around it only touches
// atomic numbers and never allocates.
unsafe impl GlobalAlloc for Heap {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Heap::more(layout.size());
        System.alloc(layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        Heap::more(layout.size());
        System.alloc_zeroed(layout)
    }
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        Heap::less(layout.size());
        System.dealloc(at, layout)
    }
    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        Heap::less(layout.size());
        Heap::more(size);
        System.realloc(at, layout, size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tripwire_goes_off_before_anything_is_made() {
        let mut work = Work::new(Caps::default());
        assert_eq!(work.table([8, 8, 8]).unwrap(), 512);
        assert_eq!(work.table([8; 1_024]).unwrap_err().code, Code::TooLarge);
        assert_eq!(work.joint(&Size::of(1)).unwrap_err().code, Code::TooLong);
        assert_eq!(work.joint(&Size::product([8; 1_024])).unwrap_err().code, Code::TooLong);
        assert_eq!((work.visited(), work.stages[&Stage::Generate].largest_table), (0, Some(512)));
        // a loop that needs no memory is stopped by the numbers it reads
        let mut steps = 0u64;
        let why = loop {
            if let Err(why) = work.read(1_000, 10) {
                break why;
            }
            steps += 1;
        };
        assert_eq!((why.code, steps), (Code::TooLong, 50_000));
        let mut tiny = Work::new(Caps::tiny());
        assert!(tiny.joint(&Size::of(1 << 15)).is_ok() && tiny.joint(&Size::of(1 << 15)).is_ok());
        assert_eq!(tiny.joint(&Size::of(1)).unwrap_err().code, Code::TooLong);
    }
}
