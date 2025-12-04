import random
import threading
import time
from typing import Generic, TypeVar, Optional, Dict, List, Tuple

# --- Configuration Constants ---
MAX_LEVEL = 16  # Maximum number of levels allowed in the skip list
P = 0.5         # Probability factor for increasing the level of a new node (0.5 is common)

# --- Type Definitions ---
K = TypeVar('K', bound=object) # Keys must be orderable
V = TypeVar('V', bound=object)

# =============================================================================
# 1. CORE SKIP LIST DATA STRUCTURE (Task 1)
# =============================================================================

class SkipListNode(Generic[K, V]):
    """Represents a node in the Skip List."""
    def __init__(self, key: Optional[K], value: Optional[V], level: int):
        self.key: Optional[K] = key
        self.value: Optional[V] = value
        # 'forward' is a list of references to the next node at each level
        # Size is level + 1 (for levels 0 up to 'level')
        self.forward: List[Optional['SkipListNode[K, V]']] = [None] * (level + 1)
        
        # Lock placeholder for fine-grained concurrency (Task 2: To be used later)
        # self.lock: threading.Lock = threading.Lock() 

    def __repr__(self) -> str:
        # Avoid printing None for the header node's key/value
        key_str = str(self.key) if self.key is not None else "HEADER"
        val_str = str(self.value) if self.value is not None else ""
        return f"Node(key={key_str}, value={val_str}, level={len(self.forward) - 1})"

# --- Skip List Implementation ---
class SkipListKVStore(Generic[K, V]):
    """
    A concurrent Skip List implementation for a Key-Value Store.

    CURRENTLY USES A COARSE-GRAINED LOCK. 
    TASK 2 REQUIREMENT: Implement fine-grained locking (e.g., lock coupling) 
    by replacing 'self.global_lock' with per-node locking logic.
    """
    
    def __init__(self):
        # Current maximum level of the entire list (initially 0)
        self.level: int = 0
        
        # Header node: A sentinel node initialized to MAX_LEVEL
        self.header: SkipListNode[K, V] = SkipListNode(None, None, MAX_LEVEL)
        
        # Coarse-grained lock for thread safety (Task 2: Replace this)
        self.global_lock: threading.Lock = threading.Lock()

    def _random_level(self) -> int:
        """Determines a random level for a new node based on the probability P."""
        lvl = 0
        while random.random() < P and lvl < MAX_LEVEL:
            lvl += 1
        return lvl

    def _find_path(self, key: K) -> Tuple[List[Optional[SkipListNode[K, V]]], Optional[SkipListNode[K, V]]]:
        """
        Helper to find the path (update array) and the node that might match the key.
        This must be called under a lock in the current setup.
        """
        update: List[Optional[SkipListNode[K, V]]] = [None] * (MAX_LEVEL + 1)
        current = self.header

        for i in range(self.level, -1, -1):
            while (current.forward[i] is not None and 
                   current.forward[i].key is not None and 
                   current.forward[i].key < key):
                current = current.forward[i]
            update[i] = current

        # Current should now point to the node at level 0 immediately preceding the key's location
        candidate = current.forward[0]
        return update, candidate

    # --- Search (Get) Operation ---
    def get(self, key: K) -> Optional[V]:
        """Retrieves the value associated with the given key."""
        # Task 2: Lock required due to coarse-grained locking
        with self.global_lock: 
            _, current = self._find_path(key)
            
            if current is not None and current.key == key:
                return current.value
            return None

    # --- Insertion (Put) Operation ---
    def put(self, key: K, value: V):
        """Inserts or updates a key-value pair."""
        # Task 2: Lock required due to coarse-grained locking
        with self.global_lock:
            update, current = self._find_path(key)

            # 1. Check for existing key (Update case)
            if current is not None and current.key == key:
                current.value = value
                return

            # 2. Insert case
            new_level = self._random_level()
            
            # If the new node's level is greater than the current list level, update 'update'
            if new_level > self.level:
                for i in range(self.level + 1, new_level + 1):
                    update[i] = self.header
                self.level = new_level
            
            # Create the new node
            new_node = SkipListNode(key, value, new_level)
            
            # Insert the node into the list at all levels up to new_level
            for i in range(new_level + 1):
                # The node at update[i] points to the old next node
                if update[i] is not None:
                    new_node.forward[i] = update[i].forward[i]
                    update[i].forward[i] = new_node

    # --- Deletion Operation ---
    def delete(self, key: K) -> bool:
        """Removes the key-value pair associated with the key."""
        # Task 2: Lock required due to coarse-grained locking
        with self.global_lock:
            update, current = self._find_path(key)

            # 1. Key not found
            if current is None or current.key != key:
                return False

            # 2. Delete case: Unlink the node at all relevant levels
            for i in range(self.level + 1):
                if update[i] is not None and update[i].forward[i] == current:
                    update[i].forward[i] = current.forward[i]

            # 3. Update list level if necessary (remove empty top levels)
            while self.level > 0 and self.header.forward[self.level] is None:
                self.level -= 1
            
            return True

# =============================================================================
# 2. BENCHMARKING COMPONENTS (Tasks 3 & 4)
# =============================================================================

class BenchmarkResult:
    """Structure to hold benchmark data."""
    def __init__(self, threads: int, duration: float, operations: int):
        self.threads = threads
        self.duration = duration
        self.operations = operations
        self.throughput = operations / duration if duration > 0 else 0
        self.latency = duration / operations * 1000 if operations > 0 else 0 # Latency in ms

# --- Single-Threaded Baseline (Task 4) ---
class SingleThreadedBaseline:
    """Baseline using a standard Python dictionary, ensuring thread-safe operations."""
    def __init__(self):
        self._store: Dict[str, str] = {}
        # Although the store is single-threaded, we use a lock for fair comparison 
        # with the overhead of a thread-safe implementation.
        self._lock = threading.Lock() 
        
    def put(self, key: str, value: str):
        with self._lock:
            self._store[key] = value
        
    def get(self, key: str) -> Optional[str]:
        with self._lock:
            return self._store.get(key)
    
    def delete(self, key: str) -> bool:
        with self._lock:
            if key in self._store:
                del self._store[key]
                return True
            return False

# --- Worker Function for Concurrent Load ---
def worker(store, keys: List[str], ops_per_thread: int, write_ratio: float, results: List[Tuple[float, int]]):
    """
    Simulates a worker thread performing a mix of PUT and GET operations.
    """
    start_time = time.perf_counter()
    ops_executed = 0
    
    # Use a thread-local random seed for better distribution
    random.seed(threading.get_ident() + time.time())
    
    for i in range(ops_per_thread):
        # Rotate through the list of keys
        key_index = i % len(keys)
        key = keys[key_index]
        value = f"value_{key}"
        
        # Decide between PUT and GET (and DELETE)
        op_rand = random.random()
        
        if op_rand < write_ratio:
            # PUT operation (write/update)
            store.put(key, value)
        elif op_rand < (write_ratio * 1.5): # Use a small chance for deletion
             store.delete(key)
        else:
            # GET operation (read)
            store.get(key)
        
        ops_executed += 1
        
    end_time = time.perf_counter()
    results.append((end_time - start_time, ops_executed))

# --- Main Benchmarking Function ---
def run_benchmark(store_class, num_threads_list: List[int], total_ops: int, write_ratio: float):
    """
    Runs the benchmark for a given store implementation across different thread counts.
    """
    print(f"\n## 📈 Benchmarking {store_class.__name__} (Write Ratio: {write_ratio*100:.0f}%)")
    all_results: List[BenchmarkResult] = []
    
    # Pre-generate a reasonable set of unique keys (e.g., 20,000 keys)
    UNIQUE_KEY_COUNT = 20000
    unique_keys = [f"key_{i}" for i in range(UNIQUE_KEY_COUNT)]
    
    # Pre-populate the store with some data for realistic lookups
    store_init = store_class()
    for key in unique_keys[:UNIQUE_KEY_COUNT // 2]:
        store_init.put(key, f"init_value_{key}")

    for num_threads in num_threads_list:
        print(f"  > Running with {num_threads} threads...")
        # Create a fresh store instance for each thread count, initialized with the prepopulated state
        store = store_class()
        
        # NOTE: In a real benchmark, you would deep-copy the initial state here.
        # For this simplified benchmark, we just re-initialize the store's type.

        threads: List[threading.Thread] = []
        thread_results: List[Tuple[float, int]] = []
        
        ops_per_thread = total_ops // num_threads if num_threads > 0 else total_ops
        
        start_total = time.perf_counter()
        
        # Create and start threads
        for _ in range(num_threads):
            t = threading.Thread(
                target=worker, 
                args=(store, unique_keys, ops_per_thread, write_ratio, thread_results)
            )
            threads.append(t)
            t.start()
            
        # Wait for all threads to complete
        for t in threads:
            t.join()
        
        end_total = time.perf_counter()
        
        # --- Aggregate and Calculate Metrics ---
        total_ops_executed = sum(r[1] for r in thread_results)
        
        # Use the total elapsed time for throughput calculation
        total_duration = end_total - start_total
        
        result = BenchmarkResult(num_threads, total_duration, total_ops_executed)
        all_results.append(result)

    # Print summary table (Task 3)
    print("\n### Results Summary")
    print("| Threads | Throughput (Ops/sec) | Latency (ms/op) |")
    print("|---------|----------------------|-----------------|")
    for r in all_results:
        print(f"| {r.threads:<7} | {r.throughput:^20.2f} | {r.latency:^15.4f} |")
    
    return all_results

# =============================================================================
# 3. MAIN EXECUTION BLOCK (Run the Benchmarks)
# =============================================================================
if __name__ == "__main__":
    
    # --- Configuration ---
    TOTAL_OPS = 2_000_000  # Total operations to perform across all threads
    THREAD_COUNTS = [1, 4, 8, 16]
    READ_HEAVY_RATIO = 0.1 # Approx 10% Write/Delete, 90% Read
    WRITE_HEAVY_RATIO = 0.8 # Approx 80% Write/Delete, 20% Read
    
    print("==================================================================")
    print("Concurrent Skip List Key-Value Store Benchmark")
    print("Goal: Implement fine-grained locking and observe scaling.")
    print(f"Total Operations per Test: {TOTAL_OPS:,}")
    print("==================================================================")
    
    # 1. Benchmark the Single-Threaded Baseline (Run only at 1 thread for reference)
    baseline_results = run_benchmark(
        SingleThreadedBaseline, 
        [1], # Only 1 thread for baseline measurement
        TOTAL_OPS // 4, # Use fewer ops for baseline to save time, but scaled correctly
        READ_HEAVY_RATIO
    )
    
    # --- Performance Note ---
    print("\n--- ⚠️ IMPORTANT CONCURRENCY NOTE ⚠️ ---")
    print("The SkipListKVStore below uses a **single global lock**.")
    print("Expect its throughput to **not scale** well beyond 1 thread (Task 2 is required!).")
    print("------------------------------------------")

    # 2. Benchmark the Concurrent Skip List (Read-Heavy Load)
    concurrent_sl_results_read = run_benchmark(
        SkipListKVStore, 
        THREAD_COUNTS, 
        TOTAL_OPS, 
        READ_HEAVY_RATIO
    )
    
    # 3. Benchmark the Concurrent Skip List (Write-Heavy Load)
    concurrent_sl_results_write = run_benchmark(
        SkipListKVStore, 
        THREAD_COUNTS, 
        TOTAL_OPS, 
        WRITE_HEAVY_RATIO
    )
    
    print("\n==================================================================")
    print("Final Analysis Summary for Task 4:")
    print("1. **Baseline vs. 1-Thread SkipList:** The SingleThreadedBaseline (Python dict) should show **higher throughput** than the 1-thread SkipList, due to the SkipList's inherent overhead (pointers, levels, randomness).")
    print("2. **Coarse-Grained Scaling (Current Code):** In the SkipList results, you will observe **minimal or negative scaling** as thread count increases (8/16 threads). This is due to the severe **lock contention** from the single global lock.")
    print("3. **Your Goal (Fine-Grained):** After implementing **fine-grained locking**, the SkipList's throughput, especially under **Read-Heavy** load, should increase significantly with more threads (4, 8, 16), demonstrating the mastery of concurrency required by the project.")
    print("==================================================================")
