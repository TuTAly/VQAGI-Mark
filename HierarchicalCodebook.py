class HierarchicalCodebook:
    def __init__(self, codebook_vectors, replacement_ratio=1.0,
                 mapping_save_path="codebook_index_mapping.json",
                 pairs_save_path="codebook_pairs.json",
                 load_mapping=False, load_pairs=False):

        if not isinstance(codebook_vectors, np.ndarray):
            raise TypeError("codebook_vectors must be a NumPy array")
        if codebook_vectors.ndim != 2:
            if not (load_mapping and load_pairs and codebook_vectors.shape[0] > 0):
                raise ValueError("codebook_vectors must be a 2D array (size, dim) unless loading mapping and pairs.")

        print("Initializing HierarchicalCodebook (Pairing Mode)...")
        self.codebook = codebook_vectors
        self.codebook_size = codebook_vectors.shape[0]
        self.feature_dim = codebook_vectors.shape[1]
        self.replacement_ratio = replacement_ratio
        self.mapping_save_path = mapping_save_path
        self.pairs_save_path = pairs_save_path

        self.pairs = []
        self.unassigned_indices = set(range(self.codebook_size))
        self.red_list = set()
        self.green_list = set()
        self.index_mapping = {}

        loaded_pairs = False
        loaded_mapping = False

        if load_pairs:
            loaded_pairs = self.load_pairs(self.pairs_save_path)
            if loaded_pairs:
                max_index_in_pairs = 0
                if self.pairs:
                    max_index_in_pairs = max(max(p) for p in self.pairs)
                if self.codebook_size <= max_index_in_pairs or self.codebook_size == 0:
                    print(
                        f"Warning: Adjusting internal codebook size based on loaded pairs to {max_index_in_pairs + 1}")
                    self.codebook_size = max_index_in_pairs + 1
                    self.unassigned_indices = set(range(self.codebook_size))

                self._reconstruct_state_from_pairs()

        if load_mapping:
            loaded_mapping = self.load_mapping(self.mapping_save_path)
            if loaded_mapping and not loaded_pairs:
                print(
                    "Warning: Mapping loaded, but pair list was not. Red/Green lists populated, but pairing info missing.")
                self.red_list = set(self.index_mapping.keys())
                self.green_list = set(self.index_mapping.values())
                max_index_in_mapping = 0
                if self.index_mapping:
                    all_indices = list(self.index_mapping.keys()) + list(self.index_mapping.values())
                    max_index_in_mapping = max(all_indices) if all_indices else -1
                if self.codebook_size <= max_index_in_mapping or self.codebook_size == 0:
                    print(
                        f"Warning: Adjusting internal codebook size based on loaded mapping to {max_index_in_mapping + 1}")
                    self.codebook_size = max_index_in_mapping + 1
                    self.unassigned_indices = set(range(self.codebook_size)) - self.red_list - self.green_list
        self.red_list_tensor = torch.tensor(list(self.red_list), dtype=torch.long, device=device)

        calculation_needed = False
        if loaded_pairs and loaded_mapping:
            print("Successfully loaded pair list and index mapping from files.")
        elif loaded_pairs and not loaded_mapping:
            print("Loaded pair list, but not mapping. Will generate mapping from loaded pairs.")
            self._create_red_green_lists()
            if self.index_mapping:
                self.save_mapping(self.mapping_save_path)
            else:
                print("Warning: Mapping generation from loaded pairs failed or resulted in empty mapping. Not saving.")
        elif not loaded_pairs and loaded_mapping:
            print("Loaded mapping, but not pair list. Will use loaded mapping and skip pair calculation.")
        else:
            if self.codebook_size == 0 or self.feature_dim == 0 or np.all(self.codebook == 0):
                print(
                    "Error: Cannot compute pairs/mapping. Codebook vectors are missing or zero (and loading failed or was not requested).")
                raise ValueError("Codebook vectors required for calculation but not provided or loaded.")
            else:
                print("Will compute pair list and index mapping.")
                calculation_needed = True

        if calculation_needed:
            self._build_pairs()
            if not self.pairs:
                print("Error: Pair building failed or resulted in an empty pair list. Cannot proceed.")
                raise RuntimeError("Failed to build codebook pairs.")
            self._create_red_green_lists()
            if self.index_mapping:
                self.save_mapping(self.mapping_save_path)
            else:
                print(
                    "Warning: Mapping generation from computed pairs failed or resulted in empty mapping. Not saving.")

        print("HierarchicalCodebook initialization complete.")
        print(f"  - Codebook size used: {self.codebook_size}")
        print(f"  - Number of pairs: {len(self.pairs)}")
        print(f"  - Mapping size: {len(self.index_mapping)}")
        print(f"  - Unassigned indices: {len(self.unassigned_indices)}")

    def _build_pairs(self):
        print("Calculating similarity matrix...")
        if self.codebook is None or self.codebook.shape[0] == 0:
            raise ValueError("Cannot build pairs: Codebook vectors not available.")
        try:
            norms = np.linalg.norm(self.codebook, axis=1, keepdims=True)
            zero_norm_mask = (norms < 1e-10).flatten()
            if np.any(zero_norm_mask):
                print(
                    f"Warning: Found {np.sum(zero_norm_mask)} zero-norm vectors in the codebook. Similarities involving them will be 0.")
                norms[zero_norm_mask.reshape(-1, 1)] = 1e-10

            norm_codebook = self.codebook / norms
            sim_matrix = cosine_similarity(norm_codebook)
            del norm_codebook, norms
            gc.collect()
        except MemoryError:
            print("Error: Out of memory while computing the full similarity matrix.")
            raise
        np.fill_diagonal(sim_matrix, -np.inf)
        sim_matrix[zero_norm_mask, :] = -np.inf
        sim_matrix[:, zero_norm_mask] = -np.inf

        print(f"Pairing {self.codebook_size} codebook vectors...")
        assigned_mask = np.zeros(self.codebook_size, dtype=bool)
        num_pairs_formed = 0
        target_pairs = self.codebook_size // 2
        self.pairs = []

        for i in range(target_pairs):
            valid_entries_mask = np.isfinite(sim_matrix)
            if not np.any(valid_entries_mask):
                print(f"Warning: Stopping pairing at round {i + 1}. No more finite similarity values found.")
                break

            max_val = np.max(sim_matrix[valid_entries_mask])
            candidates = np.argwhere(sim_matrix == max_val)
            if len(candidates) == 0:
                print(f"Warning: Stopping pairing at round {i + 1}. Could not find index for max value {max_val}.")
                break
            idx1, idx2 = candidates[0]

            if sim_matrix[idx1, idx2] <= -np.inf:
                print(
                    f"Warning: Stopping pairing at round {i + 1}. Max similarity found is -inf (Shouldn't happen here).")
                break

            self.pairs.append(tuple(sorted((int(idx1), int(idx2)))))
            assigned_mask[idx1] = True
            assigned_mask[idx2] = True
            num_pairs_formed += 1

            sim_matrix[idx1, :] = -np.inf
            sim_matrix[:, idx1] = -np.inf
            sim_matrix[idx2, :] = -np.inf
            sim_matrix[:, idx2] = -np.inf

            if (num_pairs_formed % 500 == 0) or (num_pairs_formed == target_pairs):
                print(f"  Pairs formed: {num_pairs_formed}/{target_pairs}")

            if num_pairs_formed % 1000 == 0:
                gc.collect()

        del sim_matrix
        gc.collect()

        self.unassigned_indices = set(np.where(~assigned_mask)[0])

        print(f"\nPair building completed.")
        print(f"  Total pairs formed: {len(self.pairs)}")
        if self.unassigned_indices:
            print(
                f"  Note: {len(self.unassigned_indices)} indices remain unassigned (expected if codebook size is odd).")
        else:
            print(f"  All {self.codebook_size} indices successfully assigned to pairs.")

        if hasattr(self, 'pairs_save_path') and self.pairs_save_path:
            self.save_pairs(self.pairs_save_path)
        else:
            print("Warning: Pair save path (pairs_save_path) not set. Skipping saving the pair list.")

        print("\nAnalyzing similarities within formed pairs...")
        self._analyze_pair_similarities_direct()

    def _analyze_pair_similarities_direct(self):
        if not self.pairs:
            print("No pairs available for similarity analysis.")
            return
        if self.codebook is None or np.all(self.codebook == 0):
            print("Codebook vectors not available, skipping similarity analysis.")
            return

        similarities = []
        count = 0
        print("  Starting pair similarity analysis...")
        for idx1, idx2 in self.pairs:
            if idx1 >= self.codebook.shape[0] or idx2 >= self.codebook.shape[0]:
                print(
                    f"Warning: Pair ({idx1}, {idx2}) contains out-of-bounds index for codebook shape {self.codebook.shape}. Skipping similarity calculation for this pair.")
                continue
            vec1 = self.codebook[idx1]
            vec2 = self.codebook[idx2]
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            if norm1 > 1e-9 and norm2 > 1e-9:
                sim = np.dot(vec1, vec2) / (norm1 * norm2)
                similarities.append(sim)
            else:
                similarities.append(0.0)
            count += 1
            if count % 2000 == 0:
                print(f"    Analyzed similarities for {count}/{len(self.pairs)} pairs...")

        similarities = np.array(similarities)
        print("  Pair similarity analysis complete.")

        print(f"\n===== Pair Similarity Analysis Results =====")
        if len(similarities) > 0:
            print(f"  Pairs analyzed: {len(similarities)}")
            print(f"  Mean similarity: {np.mean(similarities):.4f}")
            print(f"  Min similarity: {np.min(similarities):.4f}")
            print(f"  Max similarity: {np.max(similarities):.4f}")
            print(f"  Std Dev of similarity: {np.std(similarities):.4f}")
        else:
            print("  No valid similarity values to analyze.")

    def _create_red_green_lists(self):
        self.red_list.clear()
        self.green_list.clear()
        self.index_mapping.clear()

        if not self.pairs:
            print("Warning: Cannot create red/green lists as the pair list is empty.")
            return

        print("Creating red/green lists from pairs...")
        rng_state = np.random.get_state()
        np.random.seed(42)
        for idx1, idx2 in self.pairs:
            if np.random.random() < 0.5:
                red_idx, green_idx = idx1, idx2
            else:
                red_idx, green_idx = idx2, idx1
            self.red_list.add(red_idx)
            self.green_list.add(green_idx)
            self.index_mapping[int(red_idx)] = int(green_idx)
        np.random.set_state(rng_state)

        print(f"\n===== Red/Green List Statistics =====")
        print(f"  Pairs processed: {len(self.pairs)}")
        print(f"  Red list size: {len(self.red_list)}")
        print(f"  Green list size: {len(self.green_list)}")
        expected_total = len(self.pairs) * 2
        actual_total = len(self.red_list) + len(self.green_list)
        if actual_total != expected_total:
            print(
                f"  Warning: Red/Green list total ({actual_total}) does not match expected ({expected_total}). May be due to duplicate indices in loaded pairs or mapping.")

    def get_random_replacement_org(self, original_idx):
        if original_idx in self.red_list and np.random.random() < self.replacement_ratio:
            return self.index_mapping.get(original_idx, original_idx)
        return original_idx

    def get_random_replacement(self, original_idx, log_ratio_value, threshold):
        try:
            log_ratio_val = float(log_ratio_value)
            threshold_val = float(threshold)
        except (ValueError, TypeError):
            print(
                f"Warning: Invalid log_ratio_value ({log_ratio_value}) or threshold ({threshold}). Skipping replacement check.")
            return original_idx

        replace_decision = np.random.random() < self.replacement_ratio

        if (original_idx in self.red_list and
                replace_decision and
                log_ratio_val <= threshold_val):
            replacement = self.index_mapping.get(original_idx)
            if replacement is not None and replacement != original_idx:
                return replacement
            else:
                return original_idx
        return original_idx

    def save_mapping(self, filepath):
        print(f"Saving index mapping to {filepath}...")
        if not self.index_mapping:
            print("Warning: Index mapping is empty, nothing to save.")
            return
        try:
            serializable_mapping = {int(k): int(v) for k, v in self.index_mapping.items()}
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(serializable_mapping, f, indent=4, ensure_ascii=False)
            print(f"Successfully saved {len(self.index_mapping)} mapping entries.")
        except TypeError as e:
            print(f"Error: Failed to serialize index mapping. Check data types. Error: {e}")
        except Exception as e:
            print(f"Error: Failed to save index mapping to {filepath}. Error: {e}")

    def load_mapping(self, filepath):
        print(f"Attempting to load index mapping from {filepath}...")
        if not os.path.exists(filepath):
            print(f"Info: Mapping file {filepath} not found.")
            return False
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                loaded_mapping_str_keys = json.load(f)
            self.index_mapping = {int(k): int(v) for k, v in loaded_mapping_str_keys.items()}
            self.red_list = set(self.index_mapping.keys())
            self.green_list = set(self.index_mapping.values())
            print(f"Successfully loaded {len(self.index_mapping)} mapping entries from {filepath}.")
            return True
        except json.JSONDecodeError as e:
            print(f"Error: Failed to parse JSON file {filepath}. File might be corrupt. Error: {e}")
            self.index_mapping = {}
            return False
        except Exception as e:
            print(f"Error: Failed to load index mapping from {filepath}. Error: {e}")
            self.index_mapping = {}
            return False

    def save_pairs(self, filepath):
        """Saves the self.pairs list to a JSON file."""
        print(f"Saving pair list to {filepath}...")
        if not self.pairs:
            print("Warning: Pair list is empty, nothing to save.")
            return
        try:
            list_of_lists = [list(pair) for pair in self.pairs]
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(list_of_lists, f, indent=4, ensure_ascii=False)
            print(f"Successfully saved {len(self.pairs)} pairs.")
        except TypeError as e:
            print(f"Error: Error serializing pair list. Check data types. Error: {e}")
        except Exception as e:
            print(f"Error: Failed to save pair list to {filepath}. Error: {e}")

    def load_pairs(self, filepath):
        print(f"Attempting to load pair list from {filepath}...")
        if not os.path.exists(filepath):
            print(f"Info: Pair file {filepath} not found.")
            return False
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                loaded_list = json.load(f)
            self.pairs = [tuple(map(int, pair)) for pair in loaded_list if isinstance(pair, list) and len(pair) == 2]
            print(f"Successfully loaded {len(self.pairs)} pairs from {filepath}.")
            return True
        except json.JSONDecodeError as e:
            print(f"Error: Failed to parse JSON file {filepath}. File might be corrupt. Error: {e}")
            self.pairs = []
            return False
        except Exception as e:
            print(f"Error: Failed to load pair list from {filepath}. Error: {e}")
            self.pairs = []
            return False

    def _reconstruct_state_from_pairs(self):
        if not self.pairs:
            print("Warning: Cannot reconstruct state from empty pair list.")
            return
        print("Reconstructing assignment state from loaded pairs...")
        max_index_in_pairs = 0
        if self.pairs:
            max_index_in_pairs = max(max(p) for p in self.pairs) if self.pairs else -1
        if self.codebook_size <= max_index_in_pairs or self.codebook_size == 0:
            print(
                f"Note: Adjusting internal codebook size to {max_index_in_pairs + 1} based on loaded pairs for state reconstruction.")
            self.codebook_size = max_index_in_pairs + 1

        assigned_mask = np.zeros(self.codebook_size, dtype=bool)
        valid_pairs_count = 0
        indices_seen = set()
        duplicates_found = False
        for idx1, idx2 in self.pairs:
            if 0 <= idx1 < self.codebook_size and 0 <= idx2 < self.codebook_size:
                if idx1 in indices_seen or idx2 in indices_seen:
                    duplicates_found = True
                else:
                    assigned_mask[idx1] = True
                    assigned_mask[idx2] = True
                    indices_seen.add(idx1)
                    indices_seen.add(idx2)
                valid_pairs_count += 1
            else:
                print(
                    f"Warning: Loaded pair {(idx1, idx2)} contains out-of-bounds index for codebook size {self.codebook_size}. Skipping this pair.")
        if duplicates_found:
            print(
                "Warning: Duplicate indices found across different pairs in the loaded file. This might affect red/green list generation.")
        self.unassigned_indices = set(range(self.codebook_size)) - indices_seen
        print(
            f"State reconstruction complete. Valid pairs processed: {valid_pairs_count}. Indices assigned: {len(indices_seen)}. Unassigned indices: {len(self.unassigned_indices)}")
