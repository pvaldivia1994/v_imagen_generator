# Spec: image-metadata

> PNG embedded metadata + JSON sidecar with full generation parameters.

## Requirements

### R1 — PNG Embedded Metadata
The system MUST embed generation parameters as PNG text chunks (tEXt) in every generated image.

- **GIVEN** a successfully generated image,
  **WHEN** the image is saved to disk,
  **THEN** the PNG file SHALL contain tEXt chunks with generation parameters.

- **GIVEN** a PNG file with embedded metadata,
  **WHEN** read by a standard PNG metadata reader,
  **THEN** the metadata SHALL be recoverable from the tEXt chunks.

### R2 — JSON Sidecar
The system SHALL write a companion `.json` file alongside every generated PNG with identical basename.

- **GIVEN** an image saved as `image_0001.png`,
  **WHEN** the image is written,
  **THEN** a file `image_0001.json` SHALL be created in the same directory.

### R3 — Metadata Content
The metadata in both PNG and JSON MUST contain the full set of generation parameters used to produce the image.

The JSON sidecar SHALL contain at minimum:

| Field             | Type   | Description                          |
|-------------------|--------|--------------------------------------|
| `prompt`          | string | The positive prompt                   |
| `negative_prompt` | string | The negative prompt (or null)         |
| `model`           | string | Logical model name (key in settings)  |
| `model_path`      | string | Resolved absolute model path          |
| `model_type`      | string | Detected type (sd15, sdxl)            |
| `seed`            | int    | Seed used for generation              |
| `steps`           | int    | Inference steps                       |
| `cfg_scale`       | float  | Classifier-free guidance scale        |
| `scheduler`       | string | Scheduler name                        |
| `width`           | int    | Image width in pixels                 |
| `height`          | int    | Image height in pixels                |
| `loras`           | array  | List of LoRA objects with path/weight |
| `vram_profile`    | string | VRAM profile used                     |
| `created_at`      | string | ISO 8601 timestamp                    |

- **GIVEN** a generation with prompt, model, seed, and steps,
  **WHEN** metadata is written,
  **THEN** all fields listed above SHALL be present in both the PNG tEXt chunks and the JSON sidecar.

- **GIVEN** no LoRA adapters were used,
  **WHEN** metadata is written,
  **THEN** the `loras` field SHALL be an empty array.

- **GIVEN** a negative prompt was not provided,
  **WHEN** metadata is written,
  **THEN** `negative_prompt` SHALL be `null`.

### R4 — Metadata Round-Trip
The system SHOULD expose a function to read back the JSON sidecar into a structured dict.

- **GIVEN** a JSON sidecar file at path `image_0001.json`,
  **WHEN** read by `read_metadata(path)`,
  **THEN** a `dict` SHALL be returned with all fields from the metadata schema.

### R5 — Opt-Out
The system MUST respect `request.save_metadata = False` and skip both PNG embedding and JSON sidecar.

- **GIVEN** a request with `save_metadata=False`,
  **WHEN** the image is saved,
  **THEN** no tEXt chunks SHALL be written and no `.json` file SHALL be created.
