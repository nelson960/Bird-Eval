"""Procedural Abstract Reasoning task generator.

Generates abstract transformation tasks on 2D grids (similar to ARC-AGI).
Includes object extraction, symmetry, scaling, translation, and rule composition.
"""
from __future__ import annotations

import random
from typing import Any

import numpy as np

from bird.core.models import DifficultyTier, GenerationMode, TaskSample
from bird.generators.base import TaskGenerator, generator_registry


@generator_registry.register("abstract_reasoning")
class AbstractReasoningGenerator(TaskGenerator):
    """Generates procedural 2D grid transformation tasks.

    Draws on core knowledge priors: geometry, objectness, counting, and symmetry.
    """

    def __init__(self, default_grid_size: int = 10, **kwargs):
        self.default_grid_size = default_grid_size

    def generate(self, eval_spec_id: str, count: int, difficulty: float = 0.5, **kwargs) -> list[TaskSample]:
        """Generate count abstract reasoning task samples.

        Args:
            eval_spec_id: The specification ID.
            count: Number of samples.
            difficulty: 0.0 (simple translations) to 1.0 (complex compositions).
        """
        samples = []
        for _ in range(count):
            # Choose a transformation type based on difficulty
            if difficulty < 0.3:
                trans_type = random.choice(["translate", "recolor"])
            elif difficulty < 0.7:
                trans_type = random.choice(["translate", "recolor", "rotate", "reflect"])
            else:
                trans_type = random.choice(["rotate", "reflect", "scale", "compose"])

            train_pairs = []
            # Generate 3 training pairs (demonstrations)
            num_train = 3
            seed = random.randint(0, 1000000)
            
            # Use consistent rule parameters for all pairs in this sample
            rule_params = self._generate_rule_params(trans_type, difficulty)

            for _ in range(num_train):
                input_grid, output_grid = self._create_grid_pair(trans_type, rule_params)
                train_pairs.append({
                    "input": input_grid.tolist(),
                    "output": output_grid.tolist()
                })

            # Generate 1 test pair
            test_in, test_out = self._create_grid_pair(trans_type, rule_params)
            
            # Map difficulty value to DifficultyTier
            if difficulty < 0.2:
                tier = DifficultyTier.EASY
            elif difficulty < 0.5:
                tier = DifficultyTier.MEDIUM
            elif difficulty < 0.8:
                tier = DifficultyTier.HARD
            else:
                tier = DifficultyTier.EXPERT

            sample = TaskSample(
                eval_spec_id=eval_spec_id,
                generation_mode=GenerationMode.PROCEDURAL,
                input_data={"input": test_in.tolist()},
                expected_output={"output": test_out.tolist()},
                demonstrations=train_pairs,
                difficulty_tier=tier,
                generation_seed=seed,
                category_tags=["abstract_reasoning", trans_type]
            )
            samples.append(sample)
        return samples

    def mutate(self, sample: TaskSample, mutation_type: str = "paraphrase", **kwargs) -> TaskSample:
        """Mutate an abstract reasoning task (e.g. by recoloring or shifting coordinates)."""
        input_data = sample.input_data.copy()
        expected_output = sample.expected_output.copy() if sample.expected_output else None
        demonstrations = [d.copy() for d in sample.demonstrations]

        if mutation_type == "recolor":
            # Permute non-zero colors (1-9)
            color_map = list(range(10))
            active_colors = list(range(1, 10))
            shuffled = active_colors.copy()
            random.shuffle(shuffled)
            for i, c in enumerate(active_colors):
                color_map[c] = shuffled[i]

            def map_grid(grid: list[list[int]]) -> list[list[int]]:
                arr = np.array(grid)
                return np.vectorize(lambda x: color_map[x])(arr).tolist()

            input_data["input"] = map_grid(input_data["input"])
            if expected_output:
                expected_output["output"] = map_grid(expected_output["output"])
            for d in demonstrations:
                d["input"] = map_grid(d["input"])
                d["output"] = map_grid(d["output"])

        return TaskSample(
            eval_spec_id=sample.eval_spec_id,
            generation_mode=GenerationMode.METAMORPHIC,
            input_data=input_data,
            expected_output=expected_output,
            demonstrations=demonstrations,
            difficulty_tier=sample.difficulty_tier,
            category_tags=sample.category_tags + ["mutated", mutation_type]
        )

    def _generate_rule_params(self, trans_type: str, difficulty: float) -> dict[str, Any]:
        """Generate parameters for the transformation rule."""
        params: dict[str, Any] = {}
        if trans_type == "recolor":
            params["from_color"] = random.randint(1, 4)
            params["to_color"] = random.randint(5, 9)
        elif trans_type == "translate":
            params["dy"] = random.choice([-2, -1, 1, 2])
            params["dx"] = random.choice([-2, -1, 1, 2])
        elif trans_type == "rotate":
            params["k"] = random.choice([1, 2, 3])  # 90, 180, 270 degrees
        elif trans_type == "reflect":
            params["axis"] = random.choice([0, 1])  # 0: horizontal, 1: vertical
        elif trans_type == "scale":
            params["factor"] = 2
        elif trans_type == "compose":
            params["sub_rules"] = [
                self._generate_rule_params("recolor", difficulty),
                self._generate_rule_params("reflect", difficulty)
            ]
        return params

    def _create_grid_pair(self, trans_type: str, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        """Generate a random input grid and apply the rule parameters to get output grid."""
        # Create grid with a random shape/object
        size = self.default_grid_size
        grid = np.zeros((size, size), dtype=int)
        
        # Place a random shape in the grid
        shape_type = random.choice(["square", "cross", "line"])
        color = params.get("from_color", random.randint(1, 4))
        
        if shape_type == "square":
            w, h = random.randint(2, 4), random.randint(2, 4)
            y, x = random.randint(1, size - h - 2), random.randint(1, size - w - 2)
            grid[y:y+h, x:x+w] = color
        elif shape_type == "cross":
            y, x = random.randint(2, size - 3), random.randint(2, size - 3)
            grid[y, x-1:x+2] = color
            grid[y-1:y+2, x] = color
        else: # line
            y1, x1 = random.randint(1, size - 2), random.randint(1, size - 2)
            orientation = random.choice(["h", "v"])
            length = random.randint(3, 5)
            if orientation == "h":
                grid[y1, x1:min(x1+length, size-1)] = color
            else:
                grid[y1:min(y1+length, size-1), x1] = color

        # Apply transformation
        out_grid = self._apply_transformation(grid, trans_type, params)
        return grid, out_grid

    def _apply_transformation(self, grid: np.ndarray, trans_type: str, params: dict[str, Any]) -> np.ndarray:
        """Apply a specified transformation to a grid."""
        if trans_type == "recolor":
            out = grid.copy()
            from_c = params["from_color"]
            to_c = params["to_color"]
            out[out == from_c] = to_c
            return out
            
        elif trans_type == "translate":
            dy, dx = params["dy"], params["dx"]
            out = np.zeros_like(grid)
            # Find non-zero indices and shift them
            ys, xs = np.nonzero(grid)
            for y, x in zip(ys, xs):
                new_y = (y + dy) % grid.shape[0]
                new_x = (x + dx) % grid.shape[1]
                out[new_y, new_x] = grid[y, x]
            return out
            
        elif trans_type == "rotate":
            return np.rot90(grid, k=params["k"])
            
        elif trans_type == "reflect":
            axis = params["axis"]
            return np.flip(grid, axis=axis)
            
        elif trans_type == "scale":
            factor = params["factor"]
            ys, xs = np.nonzero(grid)
            if len(ys) == 0:
                return grid.copy()
            ymin, ymax = ys.min(), ys.max()
            xmin, xmax = xs.min(), xs.max()
            
            sub = grid[ymin:ymax+1, xmin:xmax+1]
            color = grid[ys[0], xs[0]]
            
            scaled_sub = np.repeat(np.repeat(sub > 0, factor, axis=0), factor, axis=1) * color
            
            out = np.zeros_like(grid)
            sy, sx = scaled_sub.shape
            if sy <= grid.shape[0] and sx <= grid.shape[1]:
                ny = (grid.shape[0] - sy) // 2
                nx = (grid.shape[1] - sx) // 2
                out[ny:ny+sy, nx:nx+sx] = scaled_sub
            else:
                out[:min(sy, grid.shape[0]), :min(sx, grid.shape[1])] = scaled_sub[:min(sy, grid.shape[0]), :min(sx, grid.shape[1])]
            return out
            
        elif trans_type == "compose":
            out = grid.copy()
            out = self._apply_transformation(out, "recolor", params["sub_rules"][0])
            out = self._apply_transformation(out, "reflect", params["sub_rules"][1])
            return out
            
        return grid.copy()
