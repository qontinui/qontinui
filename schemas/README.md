# Qontinui JSON Schemas

This directory contains JSON Schema definitions for all Pydantic models in the Qontinui library. These schemas can be used by TypeScript/JavaScript frontends for type validation, code generation, and IDE support.

## Generated Schema File

**`qontinui-schemas.json`** - Contains all model definitions in JSON Schema format (draft-07)

## Usage

### TypeScript/JavaScript

#### 1. Using with TypeScript Type Generation

You can use tools like `json-schema-to-typescript` to generate TypeScript types:

```bash
npm install -g json-schema-to-typescript
json2ts schemas/qontinui-schemas.json -o src/types/qontinui.d.ts
```

#### 2. Using with Runtime Validation (Ajv)

```typescript
import Ajv from 'ajv';
import schemas from './schemas/qontinui-schemas.json';

const ajv = new Ajv();

// Validate an Action object
const actionSchema = schemas.definitions.Action;
const validate = ajv.compile(actionSchema);

const action = {
  id: 'action1',
  type: 'CLICK',
  name: 'Click Login Button',
  config: {
    target: {
      type: 'image',
      imageIds: ['login-button']
    }
  }
};

if (validate(action)) {
  console.log('Action is valid!');
} else {
  console.error('Validation errors:', validate.errors);
}
```

#### 3. Using with Zod

Convert JSON Schema to Zod schemas using `json-schema-to-zod`:

```bash
npm install json-schema-to-zod
```

#### 4. Direct JSON Schema Validation

```javascript
import { Validator } from 'jsonschema';
import schemas from './schemas/qontinui-schemas.json';

const validator = new Validator();

// Validate a Workflow
const workflowSchema = schemas.definitions.Workflow;
const result = validator.validate(myWorkflow, workflowSchema);

if (result.valid) {
  console.log('Workflow is valid!');
} else {
  console.error('Errors:', result.errors);
}
```

## Available Schemas

There is a definition for each name that `qontinui.config.models` exports:

- `Action` and `Workflow`, with what they consist of
- The configuration of each type of action, such as `ClickActionConfig` and `ExistsActionConfig`.
  `ACTION_CONFIG_MAP` in `src/qontinui/config/models/action.py` says which belongs to which type
- Each type of target, and `TargetConfig` for any of them
  Always write its `type`: the loader is stricter than the schema, which also allows targets
  without one that the loader refuses
- Search options, verification, geometry and the other parts that these share
- The enums, such as `MouseButton` and `SearchStrategy`

## Regenerating Schemas

After a change of the models, write the file again and commit it:

```bash
poetry run python scripts/export_schemas.py
```

With `--check` the script writes nothing and fails if the file is not current. CI runs that.

Some of the definitions come from the `qontinui-schemas` package. `x-from-qontinui-schemas`
marks them: it is `true`, or lists the properties that a model inherits. A change in that
package can make the file stale too, but the check only prints a notice of it.

## Schema Structure

The generated `qontinui-schemas.json` file has the following structure:

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "Qontinui Schema Definitions",
  "description": "JSON Schema definitions for Qontinui Pydantic models",
  "version": "1.0.0",
  "definitions": {
    "Action": { ... },
    "Workflow": { ... },
    "ClickActionConfig": { ... },
    ...
  }
}
```

Each definition in the `definitions` object is a complete JSON Schema that can be used independently or referenced by other schemas.

## Field Naming

The schemas respect the Pydantic field aliases, using camelCase naming (e.g., `mouseButton`, `clickTarget`) which is standard in JavaScript/TypeScript, while the Python models use snake_case (e.g., `mouse_button`, `click_target`).

## Support

For issues or questions about the schemas:
1. Check the Pydantic models in `src/qontinui/config/models/`
2. Refer to the main Qontinui documentation
3. File an issue in the repository

## License

These schemas are part of the Qontinui library and are subject to the same license.
