#!/usr/bin/env node

import { readFileSync, realpathSync, writeFileSync } from 'fs';
import { pathToFileURL } from 'url';
import { parse as babelParse } from '@babel/parser';
import traverse from '@babel/traverse';
import ts from 'typescript';

const REQUEST_METHODS = new Set(['get', 'post', 'put', 'patch', 'delete', 'head', 'options']);

// Calls that give a component made from the function they get
const COMPONENT_WRAPPERS = new Set(['memo', 'forwardRef', 'observer']);

const STATE_HOOKS = new Set([
  'useState', 'useReducer', 'useContext', 'useRef', 'useMemo', 'useCallback',
]);

// Calls that change the object they get first
const MERGES = /assign|merge|extend/i;

// Functions that only look at what they get, by how their names begin
const READERS = /^(log|debug|info|warn|error|print|assert|validate|freeze)/i;

// Methods of arrays that change them
const CHANGING_METHODS = new Set([
  'push', 'pop', 'shift', 'unshift', 'splice', 'sort', 'reverse', 'fill', 'copyWithin',
]);

// Modules whose `Link` opens another page
const LINK_MODULES = new Set([
  'next/link', 'next/navigation', 'react-router', 'react-router-dom',
]);

// Hooks whose result opens another page
const NAVIGATION_HOOKS = new Set(['useNavigate', 'useRouter', 'useHistory']);

/**
 * QontinUI TypeScript/JavaScript Parser
 *
 * Parses TypeScript and JavaScript files to extract:
 * - Component definitions (function, class, arrow function)
 * - React hooks (useState, useReducer, useContext, etc.)
 * - Conditional rendering patterns
 * - Event handlers
 * - Import/export relationships, with the function behind each export
 * - Module and function directives ('use client', 'use server')
 * - Hook calls, with the module each hook comes from and what the code reads from it
 * - fetch and axios calls
 * - JSX element hierarchy
 */

class TypeScriptParser {
  constructor() {
    this.results = {};
  }

  /**
   * Parse a single file and extract all relevant information
   */
  parseFile(filePath, extractTypes, settings) {
    try {
      const sourceCode = readFileSync(filePath, 'utf-8');
      this.sourceCode = sourceCode;

      let ast;
      try {
        ast = this.parseSource(filePath, sourceCode);
      } catch (parseError) {
        console.error(`Babel parse error for ${filePath}: ${parseError.message}`, { file: 'stderr' });
        return {
          error: parseError.message,
          components: [],
          state_variables: [],
          conditional_renders: [],
          event_handlers: [],
          imports: [],
          exports: [],
        };
      }

      const fileResult = {
        components: [],
        state_variables: [],
        conditional_renders: [],
        event_handlers: [],
        imports: [],
        exports: [],
        jsx_elements: [],
        navigation_links: [],  // Links that navigate between routes/states
        directives: ast.program.directives.map(d => d.value.value),
        directive_functions: [],  // Functions with a directive of their own
        hook_calls: [],
        requests: [],
        settings: {},
        computed_settings: [],  // Names of settings whose value the file does not show
      };

      // The default exports of this file, with the path of what they export
      const defaultExports = [];

      // Store 'this' reference for use inside visitor callbacks
      const self = this;

      // Track navigation-related imports (Link from next/link, useRouter, etc.)
      const navigationImports = new Set();

      traverse.default(ast, {
        // Extract imports
        ImportDeclaration(path) {
          const source = path.node.source.value;

          // Track navigation-related imports
          if (LINK_MODULES.has(source)) {
            path.node.specifiers.forEach(spec => {
              const localName = spec.local.name;
              if (localName === 'Link' || localName === 'useRouter' || localName === 'useNavigate') {
                navigationImports.add(localName);
              }
            });
          }

          if (!extractTypes.includes('imports')) return;

          const importInfo = {
            source,
            specifiers: path.node.specifiers.map(spec => {
              if (spec.type === 'ImportDefaultSpecifier') {
                return { type: 'default', name: spec.local.name };
              } else if (spec.type === 'ImportNamespaceSpecifier') {
                return { type: 'namespace', name: spec.local.name };
              } else {
                return {
                  type: 'named',
                  name: spec.local.name,
                  imported: spec.imported?.name || spec.local.name,
                };
              }
            }),
            line: path.node.loc?.start.line || 0,
          };
          fileResult.imports.push(importInfo);
        },

        // Extract exports
        ExportNamedDeclaration(path) {
          if (!extractTypes.includes('imports')) return;

          const named = self.extractNamedExports(path);
          fileResult.exports.push(...named);
          if (path.node.source) return;
          named.forEach((info, index) => {
            if (info.type === 'default') {
              defaultExports.push([info, path.get(`specifiers.${index}.local`)]);
            }
          });
        },

        ExportAllDeclaration(path) {
          if (!extractTypes.includes('imports')) return;

          fileResult.exports.push({
            type: 'all',
            name: '*',
            line: path.node.loc?.start.line || 0,
            source: path.node.source.value,
            is_type: path.node.exportKind === 'type',
          });
        },

        ExportDefaultDeclaration(path) {
          if (!extractTypes.includes('imports')) return;

          const name = path.node.declaration.id?.name ||
                      path.node.declaration.name ||
                      'default';
          const info = {
            type: 'default',
            name,
            line: path.node.loc?.start.line || 0,
            source: self.importSource(path.get('declaration')),
            is_type: path.node.declaration.type === 'TSInterfaceDeclaration',
            function: self.extractFunction(path.get('declaration')),
          };
          fileResult.exports.push(info);
          defaultExports.push([info, path.get('declaration')]);
        },

        // Extract functions that carry a directive, such as inline server actions
        Function(path) {
          const directives = path.node.body.directives;
          if (!directives?.length) return;

          fileResult.directive_functions.push({
            name: self.functionName(path),
            directives: directives.map(d => d.value.value),
            ...self.extractFunction(path),
          });
        },

        // Extract function components
        FunctionDeclaration(path) {
          if (!extractTypes.includes('components')) return;

          const component = self.extractFunctionComponent(path);
          if (component) {
            fileResult.components.push(component);
          }
        },

        'ArrowFunctionExpression|FunctionExpression|ClassExpression'(path) {
          if (!extractTypes.includes('components')) return;

          const component = path.isClass() ?
            self.extractClassComponent(path) : self.extractFunctionComponent(path);
          if (component && self.isDefinition(path, component)) {
            fileResult.components.push(component);
          }
        },

        // Extract class components
        ClassDeclaration(path) {
          if (!extractTypes.includes('components')) return;

          const component = self.extractClassComponent(path);
          if (component) {
            fileResult.components.push(component);
          }
        },

        CallExpression(path) {
          const request = self.extractRequest(path);
          if (request) fileResult.requests.push(request);

          if (!extractTypes.includes('state')) return;

          const hookCall = self.extractHookCall(path);
          if (hookCall) fileResult.hook_calls.push(hookCall);

          const calleeName = self.getCalleeName(path.node.callee);
          if (STATE_HOOKS.has(calleeName)) {
            const component = self.enclosingComponentName(path, fileResult.components);
            fileResult.state_variables.push(...self.extractHook(path, calleeName, component));
          }
        },

        // Extract event handlers
        JSXAttribute(path) {
          if (!extractTypes.includes('handlers')) return;

          const attribute = self.getJSXAttributeName(path.node);
          const value = path.get('value');
          if (!/^on[A-Z:]/.test(attribute) || !value.isJSXExpressionContainer() ||
              value.get('expression').isJSXEmptyExpression()) {
            return;
          }
          fileResult.event_handlers.push({
            ...self.extractEventHandler(value.get('expression'), attribute),
            element: self.getJSXElementName(path.parent.name),
            component: self.enclosingComponentName(path, fileResult.components),
          });
        },

        // Extract conditional rendering patterns
        JSXElement(path) {
          if (!extractTypes.includes('conditionals') && !extractTypes.includes('components')) return;

          // Extract JSX hierarchy for component analysis
          if (extractTypes.includes('components')) {
            const element = self.extractJSXElement(path);
            if (element) {
              fileResult.jsx_elements.push(element);

              // Check if this is a navigation element (Link, a with href)
              const elementName = element.name;
              const component = self.enclosingComponentName(path, fileResult.components);
              if (elementName === 'Link' && navigationImports.has('Link')) {
                // This is a Next.js or React Router Link
                const hrefProp = element.props.find(p => p.name === 'href' || p.name === 'to');
                if (hrefProp && typeof hrefProp.value === 'string' && hrefProp.value.startsWith('/')) {
                  fileResult.navigation_links.push({
                    type: 'link',
                    target: hrefProp.value,
                    line: element.line,
                    component,
                  });
                }
              } else if (elementName === 'a') {
                // Check for anchor tags with internal hrefs
                const hrefProp = element.props.find(p => p.name === 'href');
                if (hrefProp && typeof hrefProp.value === 'string' && hrefProp.value.startsWith('/')) {
                  fileResult.navigation_links.push({
                    type: 'anchor',
                    target: hrefProp.value,
                    line: element.line,
                    component,
                  });
                }
              }
            }
          }
        },

        LogicalExpression(path) {
          if (!extractTypes.includes('conditionals')) return;

          // Detect {condition && <Component />} pattern
          if (path.node.operator === '&&' && self.isJSXExpression(path.node.right)) {
            fileResult.conditional_renders.push({
              ...self.describeCondition(path, path.get('left'), fileResult.components),
              pattern: 'AND',
              renders: self.getRenderedComponents(path.node.right),
            });
          }
        },

        ConditionalExpression(path) {
          if (!extractTypes.includes('conditionals')) return;

          // Detect ternary operator: condition ? <A /> : <B />
          if (self.isJSXExpression(path.node.consequent) ||
              self.isJSXExpression(path.node.alternate)) {
            fileResult.conditional_renders.push({
              ...self.describeCondition(path, path.get('test'), fileResult.components),
              pattern: 'TERNARY',
              renders_true: self.getRenderedComponents(path.node.consequent),
              renders_false: self.getRenderedComponents(path.node.alternate),
            });
          }
        },

        IfStatement(path) {
          if (!extractTypes.includes('conditionals')) return;

          // Detect early returns: if (condition) return <Component />
          const returned = self.returnedView([path.node.consequent]);
          if (!returned) return;
          const described =
            self.describeCondition(path, path.get('test'), fileResult.components);
          // `return null` is a view that shows nothing, but only of a component itself
          const around = path.getFunctionParent();
          if (returned.type === 'NullLiteral' &&
              !(around && ['render', described.component].includes(self.functionName(around)))) {
            return;
          }
          fileResult.conditional_renders.push({
            ...described,
            pattern: 'EARLY_RETURN',
            renders: self.getRenderedComponents(returned),
          });
        },

        SwitchStatement(path) {
          if (!extractTypes.includes('conditionals')) return;

          // Detect switch (value) { case 'a': return <A />; default: return <B />; }
          const value = self.getSource(path.node.discriminant);
          path.node.cases.forEach((switchCase, index) => {
            // A case without statements runs those of the next one that has some
            const run = path.node.cases.slice(index).find(next => next.consequent.length > 0);
            const returned = run && self.returnedView(run.consequent);
            if (!self.isJSXExpression(returned)) return;
            fileResult.conditional_renders.push({
              ...self.describeCondition(
                path, path.get('discriminant'), fileResult.components),
              condition: switchCase.test ?
                         `${value} === ${self.getSource(switchCase.test)}` :
                         `default of ${value}`,
              line: switchCase.loc?.start.line || 0,
              column: switchCase.loc?.start.column || 0,
              pattern: 'SWITCH',
              renders: self.getRenderedComponents(returned),
            });
          });
        },
      });

      const components = new Set(fileResult.components.map(component => component.name));
      for (const [info, path] of defaultExports) {
        info.component = self.findComponent(path, components);
      }

      for (const name of settings) {
        const setting = self.readSetting(ast, name);
        if (setting.computed) fileResult.computed_settings.push(name);
        else if (setting.value !== undefined) fileResult.settings[name] = setting.value;
      }

      return fileResult;
    } catch (error) {
      console.error(`Error parsing ${filePath}: ${error.message}`, { file: 'stderr' });
      return {
        error: error.message,
        components: [],
        state_variables: [],
        conditional_renders: [],
        event_handlers: [],
        imports: [],
        exports: [],
      };
    }
  }

  /**
   * Parse source code as the kind of file that its extension says.
   *
   * In a .ts file `<T>x` is a type assertion, so JSX is off there. A file without imports
   * and exports is a script. The two kinds of decorators exclude each other: only the old
   * ones can stand on a parameter, only the new ones between `export` and `class`.
   */
  parseSource(filePath, sourceCode) {
    const parseWith = decorators => babelParse(sourceCode, {
      sourceType: 'unambiguous',
      allowReturnOutsideFunction: true,
      plugins: [
        ...(/\.[mc]?ts$/.test(filePath) ? [] : ['jsx']),
        'typescript',
        decorators,
        'decoratorAutoAccessors',
        'deprecatedImportAssert',
        'exportDefaultFrom',
      ],
    });

    try {
      return parseWith('decorators-legacy');
    } catch (error) {
      try {
        return parseWith('decorators');
      } catch {
        throw error;
      }
    }
  }

  /**
   * Whether a function or class expression defines the given component: it is the value of
   * a variable or the default export, itself or in calls such as `memo(...)`
   */
  isDefinition(path, component) {
    // `debounce(...)` and others also take functions, so only what is a component beyond
    // doubt counts there, in a call such as `withUser(...)` or `connect(state)(...)`
    const isView = (component.returns_jsx || component.extends === 'React.Component') &&
                   (component.name === 'default' || this.isCapitalized(component.name));
    const isWrapped = value => {
      if (!value.parentPath.isCallExpression() || value.listKey !== 'arguments') return false;
      const { callee } = value.parent;
      const name = this.getCalleeName(callee);
      return COMPONENT_WRAPPERS.has(name) ||
             isView && (/^with[A-Z]/.test(name) || callee.type === 'CallExpression');
    };

    let value = this.wrapType(path);
    while (isWrapped(value)) value = this.wrapType(value.parentPath);
    return value.parentPath.isVariableDeclarator() ||
           value.parentPath.isExportDefaultDeclaration();
  }

  /**
   * The name of the component of this file that an expression or declaration stands for,
   * or null. The result of a call stands for the component among its arguments, as in
   * `withUser(Page)`. With several, as in `withLayout(Shell, Page)`, none is named.
   */
  findComponent(path, components) {
    const names = this.componentsIn(path, components);
    return names.size === 1 ? [...names][0] : null;
  }

  /**
   * The names of the components of this file in an expression or declaration
   */
  componentsIn(path, components, seen = new Set()) {
    path = this.unwrapType(path);

    if (path.isIdentifier()) {
      const { name } = path.node;
      const binding = path.scope.getBinding(name);
      if (!binding || binding.kind === 'module' || seen.has(binding)) return new Set();
      seen.add(binding);
      if (components.has(name)) return new Set([name]);
      return binding.path.isVariableDeclarator() && binding.path.node.init ?
             this.componentsIn(binding.path.get('init'), components, seen) : new Set();
    }
    if (path.isCallExpression()) {
      return new Set(path.get('arguments').flatMap(
        argument => [...this.componentsIn(argument, components, seen)]
      ));
    }
    if (!path.isFunction() && !path.isClass()) return new Set();
    const name = this.functionName(path);
    return new Set(components.has(name) ? [name] : []);
  }

  /**
   * Extract function component information
   */
  extractFunctionComponent(path) {
    const name = this.functionName(path);
    if (!name) return null;

    let returnsJSX = path.isArrowFunctionExpression() && this.canBeJSX(path.get('body'));
    const self = this;
    path.traverse({
      ReturnStatement(returnPath) {
        if (returnPath.node.argument && self.canBeJSX(returnPath.get('argument'))) {
          returnsJSX = true;
          returnPath.stop();
        }
      },
    });

    // In another function, one with a small first letter helps to render that one
    const isHelper = path.getFunctionParent() !== null;
    if (!this.isCapitalized(name) && (!returnsJSX || isHelper)) return null;

    return {
      name,
      type: path.isArrowFunctionExpression() ? 'arrow_function' : 'function',
      line: path.node.loc?.start.line || 0,
      props: this.extractProps(path.node.params),
      children: this.extractChildComponents(path),
      returns_jsx: returnsJSX,
    };
  }

  /**
   * Extract class component information
   */
  extractClassComponent(path) {
    const name = this.functionName(path);
    if (!name) return null;

    // Check if it extends React.Component or Component
    const extendsReact = path.node.superClass && (
      path.node.superClass.name === 'Component' ||
      path.node.superClass.name === 'PureComponent' ||
      (path.node.superClass.object?.name === 'React' &&
       (path.node.superClass.property?.name === 'Component' ||
        path.node.superClass.property?.name === 'PureComponent'))
    );

    if (!extendsReact && !this.isCapitalized(name)) return null;

    const children = this.extractChildComponents(path);

    return {
      name,
      type: 'class',
      line: path.node.loc?.start.line || 0,
      props: [],
      children,
      extends: extendsReact ? 'React.Component' : 'unknown',
    };
  }

  /**
   * Extract the names that an `export { ... }` or `export <declaration>` statement exports
   */
  extractNamedExports(path) {
    const { declaration, specifiers, source, exportKind } = path.node;
    const line = path.node.loc?.start.line || 0;

    if (!declaration) {
      return specifiers.map((specifier, index) => {
        const local = source ? null : path.get(`specifiers.${index}.local`);
        const name = specifier.exported.name ?? specifier.exported.value;
        return {
          type: name === 'default' ? 'default' : 'named',
          name,
          line,
          source: source ? source.value : this.importSource(local),
          is_type: exportKind === 'type' || specifier.exportKind === 'type',
          function: local && this.extractFunction(local),
        };
      });
    }

    // An overload signature; the implementation is exported by its own statement
    if (declaration.type === 'TSDeclareFunction') return [];

    if (declaration.type === 'VariableDeclaration') {
      return path.get('declaration.declarations').flatMap(declarator =>
        Object.keys(declarator.getBindingIdentifiers()).map(name => ({
          type: 'named',
          name,
          line,
          source: null,
          is_type: Boolean(declaration.declare),
          function: declarator.node.id.type === 'Identifier' ?
                    this.extractFunction(declarator.get('init')) : null,
        }))
      );
    }

    if (!declaration.id?.name) return [];
    return [{
      type: 'named',
      name: declaration.id.name,
      line,
      source: null,
      is_type: exportKind === 'type' || Boolean(declaration.declare),
      function: this.extractFunction(path.get('declaration')),
    }];
  }

  /**
   * Skip `x as T`, `x satisfies T`, `<T>x` and `x!`, which do not change the value
   */
  unwrapType(path) {
    while (path.isTSAsExpression() || path.isTSSatisfiesExpression() ||
           path.isTSTypeAssertion() || path.isTSNonNullExpression()) {
      path = path.get('expression');
    }
    return path;
  }

  /**
   * Read a setting such as `i18n.locales` from the object that a configuration file
   * exports. Gives its value, which is undefined if it is not set, or that it is computed.
   */
  readSetting(ast, name) {
    const keys = name.split('.');
    const [first, ...others] = this.configurations(this.exportedValue(ast, keys[0]), keys[0])
      .map(configuration => this.readMember(configuration, keys));
    const isUnset = setting => !setting.computed && setting.value === undefined;
    // Then the configuration can be one of the others
    return isUnset(first) && !others.every(isUnset) ? { computed: true } : first;
  }

  /**
   * Read the value under the given keys in an object literal
   */
  readMember(object, keys) {
    let value = object;
    for (const [depth, key] of keys.entries()) {
      if (!value?.isObjectExpression()) return { computed: true };
      const properties = value.get('properties');
      const index = properties.findLastIndex(({ node }) =>
        !node.computed && (node.key?.name ?? node.key?.value) === key);
      // What is spread into the object after the property can replace it
      if (properties.slice(index + 1).some(({ node }) =>
        node.type === 'SpreadElement' || node.computed)) {
        return { computed: true };
      }
      if (index === -1) return {};
      value = properties[index].isObjectProperty() ?
              this.followConstants(properties[index].get('value'), keys[depth + 1]) : null;
    }
    const result = value?.evaluate();
    return result?.confident ? { value: result.value } : { computed: true };
  }

  /**
   * What a file exports by default or as `module.exports`. Null if it does not show that,
   * as when it exports in several places, in a condition, or changes the key afterwards.
   */
  exportedValue(ast, key) {
    const exported = [];
    let isChanged = false;
    const self = this;
    traverse.default(ast, {
      ExportDefaultDeclaration(path) {
        exported.push(path.get('declaration'));
      },
      'MemberExpression|Identifier'(path) {
        if (!path.matchesPattern('module.exports') &&
            !(path.isReferencedIdentifier() && path.node.name === 'exports')) {
          return;
        }
        const { parentPath } = path;
        if (!parentPath.isAssignmentExpression() || path.key !== 'left') {
          isChanged ||= self.changesValue(path, key);
        } else if (path.isMemberExpression()) {
          let outer = parentPath;
          while (outer.parentPath.isAssignmentExpression()) outer = outer.parentPath;
          const isAlways = parentPath.node.operator === '=' &&
                           (outer.parentPath.isExpressionStatement() ||
                            outer.parentPath.isVariableDeclarator()) &&
                           outer.findParent(around => around.isStatement()).parentPath.isProgram();
          exported.push(isAlways ? parentPath.get('right') : null);
          isChanged ||= self.isAliasChanged(parentPath.get('right'), key);
        }
      },
    });
    return exported.length === 1 && !isChanged ? exported[0] : null;
  }

  /**
   * The object literals that can be the configuration which a value stands for, and null
   * for each that the file does not show. In a call that adds to a configuration, such as
   * `withMDX(config, options)`, that is any of the arguments; the first is the most likely.
   */
  configurations(path, key, seen = new Set(), calls = new Map()) {
    path = path && this.followConstants(path, key);
    if (!path || seen.has(path.node)) return [null];
    seen.add(path.node);

    if (path.isObjectExpression()) return [path];
    if (path.isIdentifier()) {
      // A parameter of a function of this file stands for what the call gives
      const binding = path.scope.getBinding(path.node.name);
      if (!binding?.constant || this.isBindingChanged(binding, key)) return [null];
      const index = binding.scope.block.params?.indexOf(binding.identifier) ?? -1;
      const given = index === -1 ? null : calls.get(binding.scope.block)?.[index];
      return this.configurations(given, key, seen, calls);
    }
    if (path.isCallExpression()) {
      const callee = this.calledFunction(path);
      if (callee) {
        calls.set(callee.node, path.get('arguments'));
        return this.configurations(callee, key, seen, calls);
      }
      if (MERGES.test(this.getCalleeName(path.node.callee))) return [null];
      const found = path.get('arguments')
        .filter(argument => !argument.isLiteral() && !argument.isArrayExpression())
        .flatMap(argument => this.configurations(argument, key, seen, calls));
      return found.length > 0 ? found : [null];
    }
    if (path.isFunction()) {
      if (!path.get('body').isBlockStatement()) {
        return this.configurations(path.get('body'), key, seen, calls);
      }
      const returned = [];
      path.traverse({
        Function(inner) {
          inner.skip();
        },
        ReturnStatement(inner) {
          returned.push(inner.get('argument'));
        },
      });
      return returned.length === 1 && returned[0].node ?
             this.configurations(returned[0], key, seen, calls) : [null];
    }
    return [null];
  }

  /**
   * Skip types, and follow a variable that is set only once to its value. Null if the
   * object in it changes later, at least under the key if one is given.
   */
  followConstants(path, key, seen = new Set()) {
    path = this.unwrapType(path);
    if (!path.isIdentifier()) return path;
    const binding = path.scope.getBinding(path.node.name);
    if (!binding?.constant || seen.has(binding)) return path;
    seen.add(binding);
    if (binding.path.isFunctionDeclaration()) return binding.path;
    if (!binding.path.isVariableDeclarator() || !binding.path.node.init ||
        binding.path.node.id.type !== 'Identifier') {
      return path;
    }
    const value = this.followConstants(binding.path.get('init'), key, seen);
    const { confident, value: known } = value?.evaluate() ?? {};
    const isPrimitive = confident && Object(known) !== known;
    return isPrimitive || !this.isBindingChanged(binding, key) ? value : null;
  }

  /**
   * Whether the code changes the object or array in a variable, as `changesValue` says
   */
  isBindingChanged(binding, key, seen = new Set()) {
    if (!binding || seen.has(binding)) return false;
    seen.add(binding);
    return binding.referencePaths.some(reference => this.changesValue(reference, key, seen));
  }

  /**
   * Whether the code around an occurrence of an object or array changes it, as in
   * `config.basePath = '/a'`, `locales.push('de')` and `Object.assign(config, more)`, also
   * through another variable, or can change it, as in `setup(config);`.
   * What changes only under another key than the given one does not count.
   */
  changesValue(path, key, seen = new Set()) {
    const members = [];
    let value = this.wrapType(path);
    while ((value.parentPath.isMemberExpression() ||
            value.parentPath.isOptionalMemberExpression()) && value.key === 'object') {
      const { property, computed } = value.parent;
      members.push(computed ? property.value : property.name);
      value = this.wrapType(value.parentPath);
    }

    const { parentPath } = value;
    const isCall = parentPath.isCallExpression() || parentPath.isOptionalCallExpression();
    if (isCall && value.key === 'callee' && !CHANGING_METHODS.has(members.pop())) return false;
    if (key && members.length > 0 && members[0] !== undefined && members[0] !== key) return false;
    if (isCall) {
      return value.key === 'callee' ||
             value.listKey === 'arguments' &&
             this.changesArgument(parentPath, value.key, members.length > 0 ? null : key, seen);
    }
    return parentPath.isAssignmentExpression() && value.key === 'left' ||
           parentPath.isUpdateExpression() ||
           parentPath.isUnaryExpression({ operator: 'delete' }) ||
           this.isAliasChanged(value, members.length > 0 ? null : key, seen);
  }

  /**
   * The function of this file that a call runs, or null
   */
  calledFunction(call) {
    let callee = this.unwrapType(call.get('callee'));
    if (callee.isIdentifier()) {
      const binding = callee.scope.getBinding(callee.node.name);
      if (!binding?.constant) return null;
      callee = binding.path.isVariableDeclarator() ?
               this.unwrapType(binding.path.get('init')) : binding.path;
    }
    return callee.isFunction() ? callee : null;
  }

  /**
   * Whether a call changes or can change the argument at an index
   */
  changesArgument(call, index, key, seen) {
    const name = this.getCalleeName(call.node.callee);
    if (MERGES.test(name)) return index === 0;
    const callee = this.calledFunction(call);
    if (callee) {
      const parameter = callee.node.params[index];
      return parameter?.type === 'Identifier' &&
             this.isBindingChanged(callee.scope.getBinding(parameter.name), key, seen);
    }
    // A call whose result is not used is there for what it does
    const outer = call.parentPath.isAwaitExpression() ? call.parentPath : call;
    return outer.parentPath.isExpressionStatement() && !READERS.test(name);
  }

  /**
   * Whether a variable that gets the given value, as in `const other = config`, is used to
   * change it
   */
  isAliasChanged(value, key, seen = new Set()) {
    const targets = [];
    while (value.parentPath.isAssignmentExpression() && value.key === 'right') {
      targets.push(value.parent.left);
      value = this.wrapType(value.parentPath);
    }
    if (value.parentPath.isVariableDeclarator()) targets.push(value.parent.id);
    return targets.some(target =>
      target.type === 'Identifier' ?
      this.isBindingChanged(value.scope.getBinding(target.name), key, seen) :
      target.type === 'ObjectPattern' && this.extractPatternProperties(target).some(
        ({ property, name }) => (!key || property === key) &&
          this.isBindingChanged(value.scope.getBinding(name), null, seen)));
  }

  /**
   * The outermost path that only adds a type to the given value
   */
  wrapType(path) {
    while (path.parentPath.isTSAsExpression() || path.parentPath.isTSSatisfiesExpression() ||
           path.parentPath.isTSTypeAssertion() || path.parentPath.isTSNonNullExpression()) {
      path = path.parentPath;
    }
    return path;
  }

  /**
   * The module that an identifier is imported from, or null
   */
  importSource(path) {
    if (!path.isIdentifier()) return null;
    const binding = path.scope.getBinding(path.node.name);
    return binding?.kind === 'module' ? binding.path.parent.source.value : null;
  }

  /**
   * Describe the function that an expression or declaration stands for.
   * Null when the file does not show it: an import, or the result of a call.
   */
  extractFunction(path, seen = new Set()) {
    path = this.unwrapType(path);

    if (path.isIdentifier()) {
      const binding = path.scope.getBinding(path.node.name);
      if (!binding || seen.has(binding)) return null;
      seen.add(binding);
      if (binding.path.isVariableDeclarator()) {
        if (binding.path.node.id.type !== 'Identifier' || !binding.path.node.init) return null;
        return this.extractFunction(binding.path.get('init'), seen);
      }
      return binding.path.isFunctionDeclaration() ?
             this.extractFunction(binding.path, seen) : null;
    }
    if (!path.isFunction()) return null;

    return {
      line: path.node.loc?.start.line || 0,
      column: path.node.loc?.start.column || 0,
      is_async: path.node.async,
      parameters: path.node.params.map(param => this.getParameterString(param)),
      requests: this.extractRequests(path),
      returned_props: this.extractReturnedProps(path),
    };
  }

  /**
   * The name a function or class is defined under, or null for an anonymous one
   */
  functionName(path) {
    if (path.node.id) return path.node.id.name;
    if (path.node.key) return path.node.key.name ?? path.node.key.value ?? null;

    let value = this.wrapType(path);
    while (value.parentPath.isCallExpression() && value.listKey === 'arguments') {
      value = this.wrapType(value.parentPath);
    }
    const { parent } = value;
    if (parent.type === 'VariableDeclarator') return parent.id.name ?? null;
    if (parent.type === 'AssignmentExpression') return parent.left.name ?? null;
    if (parent.type === 'ObjectProperty') return parent.key.name ?? parent.key.value ?? null;
    if (parent.type === 'ExportDefaultDeclaration') return 'default';
    return null;
  }

  /**
   * Get a function parameter as string
   */
  getParameterString(node) {
    if (!node) return '';

    if (node.type === 'Identifier') {
      return node.name;
    } else if (node.type === 'AssignmentPattern') {
      return this.getParameterString(node.left);
    } else if (node.type === 'RestElement') {
      return `...${this.getParameterString(node.argument)}`;
    } else if (node.type === 'TSParameterProperty') {
      return this.getParameterString(node.parameter);
    } else if (node.type === 'ObjectPattern') {
      const names = node.properties.map(prop =>
        prop.type === 'RestElement' ? this.getParameterString(prop) : this.getSource(prop.key));
      return `{${names.join(', ')}}`;
    } else if (node.type === 'ArrayPattern') {
      return `[${node.elements.map(element => this.getParameterString(element)).join(', ')}]`;
    }
    return this.getSource(node);
  }

  /**
   * The source text of a node
   */
  getSource(node) {
    return this.sourceCode.slice(node.start, node.end);
  }

  /**
   * The value of a string, or the source text of any other expression
   */
  getStringOrSource(node) {
    if (!node) return null;
    if (node.type === 'StringLiteral') return node.value;
    if (node.type === 'TemplateLiteral') return this.getSource(node).slice(1, -1);
    return this.getSource(node);
  }

  /**
   * The value of a property of an object literal, or undefined
   */
  getObjectProperty(node, name) {
    return node.properties.find(prop =>
      prop.type === 'ObjectProperty' && !prop.computed &&
      (prop.key.name ?? prop.key.value) === name)?.value;
  }

  /**
   * Extract the fetch and axios calls inside a function
   */
  extractRequests(path) {
    const requests = [];
    const self = this;
    path.traverse({
      CallExpression(callPath) {
        const request = self.extractRequest(callPath);
        if (request) requests.push(request);
      },
    });
    return requests;
  }

  /**
   * Describe a fetch or axios call, or give null for another call.
   * The method is null when the code does not write it out.
   */
  extractRequest(path) {
    const { callee, arguments: args } = path.node;
    const request = {
      line: path.node.loc?.start.line || 0,
      function: this.enclosingFunctionName(path),
    };

    const methodOf = options => {
      if (!options) return 'GET';
      if (options.type !== 'ObjectExpression') return null;
      const method = this.getObjectProperty(options, 'method');
      if (method) return method.type === 'StringLiteral' ? method.value.toUpperCase() : null;
      return options.properties.some(prop => prop.type === 'SpreadElement') ? null : 'GET';
    };

    if (callee.type === 'Identifier' && (callee.name === 'fetch' || callee.name === 'axios')) {
      request.caller = callee.name;
      if (args[0]?.type === 'ObjectExpression') {
        request.url = this.getStringOrSource(this.getObjectProperty(args[0], 'url'));
        request.method = methodOf(args[0]);
      } else {
        request.url = this.getStringOrSource(args[0]);
        request.method = methodOf(args[1]);
      }
      return request;
    }
    if (callee.type === 'MemberExpression' && !callee.computed &&
        callee.object.name === 'axios' && REQUEST_METHODS.has(callee.property.name)) {
      request.caller = 'axios';
      request.url = this.getStringOrSource(args[0]);
      request.method = callee.property.name.toUpperCase();
      return request;
    }
    return null;
  }

  /**
   * Extract the names in the `props` object that a data fetching function returns.
   * Props that the code does not write out by name are given as `...<source>`.
   */
  extractReturnedProps(path) {
    const names = new Set();

    const collect = valuePath => {
      const { node } = this.unwrapType(valuePath);
      if (node?.type !== 'ObjectExpression') return;
      const props = this.getObjectProperty(node, 'props');
      if (!props) return;
      if (props.type !== 'ObjectExpression') {
        names.add(`...${this.getSource(props)}`);
        return;
      }
      props.properties.forEach(prop => names.add(
        prop.type === 'SpreadElement' ? this.getSource(prop) :
        prop.computed ? `[${this.getSource(prop.key)}]` : prop.key.name ?? String(prop.key.value)
      ));
    };

    if (!path.get('body').isBlockStatement()) {
      collect(path.get('body'));
    } else {
      path.traverse({
        Function(innerPath) {
          innerPath.skip();
        },
        ReturnStatement(returnPath) {
          if (returnPath.node.argument) collect(returnPath.get('argument'));
        },
      });
    }

    return Array.from(names);
  }

  /**
   * Extract a call of a hook: where the hook comes from, what its result is
   * assigned to, and which members of the result the code reads
   */
  extractHookCall(path) {
    const { callee } = path.node;
    let hook = null;
    let source = null;

    if (callee.type === 'Identifier') {
      hook = callee.name;
      const binding = path.scope.getBinding(callee.name);
      if (binding?.kind === 'module') {
        const imported = binding.path.node.imported;
        hook = imported?.name ?? imported?.value ?? hook;
        source = binding.path.parent.source.value;
      }
    } else if (callee.type === 'MemberExpression' && !callee.computed) {
      hook = callee.property.name;
      source = this.importSource(path.get('callee.object'));
    }
    if (!hook || !/^use[A-Z]/.test(hook)) return null;

    const call = {
      hook,
      source,
      line: path.node.loc?.start.line || 0,
      component: this.enclosingFunctionName(path),
      name: null,
      elements: [],
      properties: [],
      uses: [],
    };

    const value = this.wrapType(path);
    const parent = value.parentPath;
    if (parent.isVariableDeclarator()) {
      const { id } = parent.node;
      if (id.type === 'Identifier') {
        call.name = id.name;
        const binding = parent.scope.getBinding(id.name);
        call.uses = (binding?.referencePaths ?? []).flatMap(ref => this.extractUses(ref));
      } else if (id.type === 'ObjectPattern') {
        call.properties = this.extractPatternProperties(id);
      } else if (id.type === 'ArrayPattern') {
        call.elements = id.elements.map(element => element?.name ?? null);
      }
    } else {
      call.uses = this.extractUses(path);
    }
    return call;
  }

  /**
   * The name of the innermost named function around a path, or null
   */
  enclosingFunctionName(path) {
    let functionPath = path.getFunctionParent();
    while (functionPath) {
      const name = this.functionName(functionPath);
      if (name) return name;
      functionPath = functionPath.getFunctionParent();
    }
    return null;
  }

  /**
   * The name of the innermost component around a path, or else of the innermost named
   * function, or null
   */
  enclosingComponentName(path, components) {
    const nameOf = around =>
      around.isFunction() || around.isClass() ? this.functionName(around) : null;
    const around = path.findParent(parent =>
      components.some(component => component.name === nameOf(parent)));
    return around ? nameOf(around) : this.enclosingFunctionName(path);
  }

  /**
   * Extract the members that the code reads from one occurrence of a value
   */
  extractUses(path) {
    const value = this.wrapType(path);
    const parent = value.parentPath;

    if (parent.isVariableDeclarator() && value.key === 'init' &&
        parent.node.id.type === 'ObjectPattern') {
      return this.extractPatternProperties(parent.node.id)
        .filter(prop => prop.property)
        .map(prop => ({ member: prop.property, argument: null }));
    }
    if (!(parent.isMemberExpression() || parent.isOptionalMemberExpression()) ||
        value.key !== 'object') {
      return [];
    }

    const { property, computed } = parent.node;
    if (computed && property.type !== 'StringLiteral') return [];
    const call = parent.parent;
    const isCalled = (call.type === 'CallExpression' || call.type === 'OptionalCallExpression') &&
                     call.callee === parent.node;
    return [{
      member: computed ? property.value : property.name,
      argument: isCalled && call.arguments[0]?.type === 'StringLiteral' ?
                call.arguments[0].value : null,
    }];
  }

  /**
   * Extract the properties and local names of an object pattern.
   * The property is null for a rest element, the name for a nested pattern.
   */
  extractPatternProperties(pattern) {
    return pattern.properties.map(prop => {
      if (prop.type === 'RestElement') {
        return { property: null, name: prop.argument.name };
      }
      const target = prop.value.type === 'AssignmentPattern' ? prop.value.left : prop.value;
      return {
        property: prop.computed ? this.getSource(prop.key) : prop.key.name ?? String(prop.key.value),
        name: target.name ?? null,
      };
    });
  }

  /**
   * Extract the variables that hold the result of a hook of React. An object pattern
   * gives one per name; a result that is not assigned gives one without a name.
   */
  extractHook(path, hookName, component) {
    const [first, second] = path.node.arguments;
    const initial = hookName === 'useReducer' ? second :
                    hookName === 'useContext' ? undefined : first;
    const variable = {
      name: null,
      setter: null,
      hook: hookName,
      line: path.node.loc?.start.line || 0,
      initial_value: this.getValueString(initial),
      type: this.inferType(initial),
      context: hookName === 'useContext' && first ? this.getSource(first) : null,
      component,
    };

    const parent = this.wrapType(path).parent;
    if (parent.type !== 'VariableDeclarator') return [variable];
    const { id } = parent;
    if (id.type === 'ObjectPattern') {
      return this.extractPatternProperties(id).map(({ name }) => ({ ...variable, name }));
    }
    if (id.type === 'ArrayPattern') {
      variable.name = id.elements[0]?.name ?? null;
      variable.setter = id.elements[1]?.name ?? null;
    } else {
      variable.name = id.name;
    }
    return [variable];
  }

  /**
   * Extract what the value of an event attribute such as `onClick` does
   */
  extractEventHandler(path, attribute) {
    const value = this.unwrapType(path);
    const event = attribute.replace(/^on:?/, '').toLowerCase();
    const isFunction = value.isFunction();
    const named = value.isCallExpression() ? value.node.callee : value.node;
    const stateChanges = new Set();
    const handler = {
      event: event === 'doubleclick' ? 'dblclick' : event,
      line: path.node.loc?.start.line || 0,
      column: path.node.loc?.start.column || 0,
      name: (!isFunction && this.getCalleeName(named)) || 'inline',
      navigation: null,
      requests: [],
    };

    if (this.isStateSetter(value)) stateChanges.add(value.node.name);
    const self = this;
    for (const functionPath of this.handlerFunctions(value)) {
      functionPath.traverse({
        CallExpression(callPath) {
          const callee = callPath.get('callee');
          if (self.isStateSetter(callee)) stateChanges.add(callee.node.name);
          handler.navigation ??= self.navigationTarget(callPath);
        },
      });
      handler.requests.push(...this.extractRequests(functionPath));
    }
    return { ...handler, state_changes: [...stateChanges] };
  }

  /**
   * The functions of this file that run when an expression is the handler of an event
   */
  handlerFunctions(path, seen = new Set()) {
    path = this.unwrapType(path);
    const from = (...paths) => paths.flatMap(inner => this.handlerFunctions(inner, seen));

    if (path.isFunction()) return [path];
    if (path.isIdentifier()) {
      const binding = path.scope.getBinding(path.node.name);
      if (!binding || seen.has(binding)) return [];
      seen.add(binding);
      if (binding.path.isFunctionDeclaration()) return [binding.path];
      return binding.path.isVariableDeclarator() && binding.path.node.init &&
             binding.path.node.id.type === 'Identifier' ? from(binding.path.get('init')) : [];
    }
    // `useCallback(() => ...)`, `debounce(save)`, `select(id)` and `this.save.bind(this)`
    if (path.isCallExpression()) return from(path.get('callee'), ...path.get('arguments'));
    if (path.isConditionalExpression()) return from(path.get('consequent'), path.get('alternate'));
    if (path.isLogicalExpression()) return from(path.get('left'), path.get('right'));
    if (path.isMemberExpression() && !path.node.computed) {
      if (path.node.property.name === 'bind') return from(path.get('object'));
      if (path.node.object.type !== 'ThisExpression') return [];
      const member = path.findParent(parent => parent.isClass())?.get('body.body')
        .find(({ node }) => node.key?.name === path.node.property.name);
      if (member?.isClassMethod()) return [member];
      if (member?.isClassProperty() && member.node.value) return from(member.get('value'));
    }
    return [];
  }

  /**
   * Whether an expression is a function of this file's scopes that sets a state variable:
   * one named as `setOpen`, which also may be a prop, or the `dispatch` of a reducer
   */
  isStateSetter(path) {
    if (!path.isIdentifier()) return false;
    const binding = path.scope.getBinding(path.node.name);
    if (!binding) return false;
    if (/^set[A-Z]/.test(path.node.name)) return true;
    return ['useState', 'useReducer'].includes(this.hookBehind(path)) &&
           binding.path.node.id.type === 'ArrayPattern' &&
           binding.path.node.id.elements[1]?.name === path.node.name;
  }

  /**
   * The name of the hook whose result a variable holds, or null
   */
  hookBehind(path) {
    if (!path.isIdentifier()) return null;
    const binding = path.scope.getBinding(path.node.name);
    if (!binding?.path.isVariableDeclarator() || !binding.path.node.init) return null;
    const init = this.unwrapType(binding.path.get('init'));
    return init.isCallExpression() ? this.getCalleeName(init.node.callee) : null;
  }

  /**
   * The path that a call such as `router.push('/about')` opens, or null
   */
  navigationTarget(path) {
    const { callee, arguments: args } = path.node;
    if (args[0]?.type !== 'StringLiteral' || !args[0].value.startsWith('/')) return null;

    const name = this.getCalleeName(callee);
    const changesPage = name === 'push' || name === 'replace';
    const holder = path.get(callee.type === 'MemberExpression' ? 'callee.object' : 'callee');
    const hook = this.hookBehind(holder);
    const navigates = hook === 'useNavigate' ||
                      changesPage && NAVIGATION_HOOKS.has(hook) ||
                      changesPage && this.importSource(holder) === 'next/router' ||
                      name === 'redirect' && this.importSource(holder) !== null;
    return navigates ? args[0].value : null;
  }

  /**
   * Extract JSX element information
   */
  extractJSXElement(path) {
    const openingElement = path.node.openingElement;
    const name = this.getJSXElementName(openingElement.name);

    return {
      name,
      line: path.node.loc?.start.line || 0,
      props: openingElement.attributes.map(attr => {
        if (attr.type === 'JSXAttribute') {
          return {
            name: this.getJSXAttributeName(attr),
            value: attr.value ? this.getValueString(attr.value) : true,
          };
        }
        return null;
      }).filter(Boolean),
      self_closing: path.node.openingElement.selfClosing,
    };
  }

  /**
   * Extract component props from function parameters
   */
  extractProps(params) {
    if (!params || params.length === 0) return [];

    const firstParam = params[0];
    const props = [];

    if (firstParam.type === 'ObjectPattern') {
      firstParam.properties.forEach(prop => {
        if (prop.type === 'ObjectProperty') {
          props.push({
            name: prop.computed ? this.getSource(prop.key) :
                  prop.key.name ?? String(prop.key.value),
            default: prop.value.type === 'AssignmentPattern' ?
                     this.getValueString(prop.value.right) : undefined,
          });
        }
      });
    } else if (firstParam.type === 'Identifier') {
      props.push({ name: firstParam.name });
    }

    return props;
  }

  /**
   * Extract child component names from JSX
   */
  extractChildComponents(path) {
    const children = new Set();
    const self = this;

    path.traverse({
      JSXElement(jsxPath) {
        const name = self.getJSXElementName(jsxPath.node.openingElement.name);
        if (name && self.isCapitalized(name)) {
          children.add(name);
        }
      },
    });

    return Array.from(children);
  }

  /**
   * Get JSX element name
   */
  getJSXElementName(node) {
    if (!node) return null;

    if (node.type === 'JSXIdentifier') {
      return node.name;
    } else if (node.type === 'JSXMemberExpression') {
      return `${this.getJSXElementName(node.object)}.${node.property.name}`;
    } else if (node.type === 'JSXNamespacedName') {
      return `${node.namespace.name}:${node.name.name}`;
    }
    return null;
  }

  /**
   * Get JSX attribute name, such as `onClick` or `xlink:href`
   */
  getJSXAttributeName(attribute) {
    return this.getJSXElementName(attribute.name);
  }

  /**
   * Get callee name from CallExpression
   */
  getCalleeName(node) {
    if (!node) return null;

    if (node.type === 'Identifier') {
      return node.name;
    } else if (node.type === 'MemberExpression') {
      return node.property.name;
    }
    return null;
  }

  /**
   * Check if expression is JSX
   */
  isJSXExpression(node) {
    if (!node) return false;
    return node.type === 'JSXElement' || node.type === 'JSXFragment';
  }

  /**
   * Whether an expression is JSX in at least one case, as in `open ? <Menu /> : null`
   */
  canBeJSX(path) {
    path = this.unwrapType(path);
    if (path.isConditionalExpression()) {
      return this.canBeJSX(path.get('consequent')) || this.canBeJSX(path.get('alternate'));
    }
    if (path.isLogicalExpression()) {
      return this.canBeJSX(path.get('left')) || this.canBeJSX(path.get('right'));
    }
    return this.isJSXExpression(path.node);
  }

  /**
   * What the kinds of conditional rendering have in common
   */
  describeCondition(path, condition, components) {
    const variables = new Set();
    const add = name => {
      if (name.isReferencedIdentifier()) variables.add(name.node.name);
    };
    if (condition.isIdentifier()) add(condition);
    condition.traverse({ Identifier: add });

    return {
      condition: this.getSource(condition.node),
      variables: [...variables],
      line: path.node.loc?.start.line || 0,
      column: path.node.loc?.start.column || 0,
      component: this.enclosingComponentName(path, components),
    };
  }

  /**
   * The JSX or the null that statements return, if the last one of them, also in a
   * block, returns one of the two; otherwise null
   */
  returnedView(statements) {
    const last = statements.at(-1);
    if (last?.type === 'BlockStatement') return this.returnedView(last.body);
    const value = last?.type === 'ReturnStatement' ? last.argument : null;
    return this.isJSXExpression(value) || value?.type === 'NullLiteral' ? value : null;
  }

  /**
   * Get rendered components from JSX expression
   */
  getRenderedComponents(node) {
    if (!node) return [];

    const components = [];

    if (node.type === 'JSXElement') {
      const name = this.getJSXElementName(node.openingElement.name);
      if (name) components.push(name);
    } else if (node.type === 'JSXFragment') {
      components.push('Fragment');
    }

    return components;
  }

  /**
   * Get value as string
   */
  getValueString(node) {
    if (!node) return null;

    if (node.type === 'StringLiteral') {
      return node.value;
    } else if (node.type === 'NumericLiteral') {
      return String(node.value);
    } else if (node.type === 'BooleanLiteral') {
      return String(node.value);
    } else if (node.type === 'NullLiteral') {
      return 'null';
    } else if (node.type === 'Identifier') {
      return node.name;
    } else if (node.type === 'ArrayExpression') {
      return '[]';
    } else if (node.type === 'ObjectExpression') {
      return '{}';
    } else if (node.type === 'JSXExpressionContainer') {
      return this.getValueString(node.expression);
    }

    return 'unknown';
  }

  /**
   * Infer the type of a variable from its initial value
   */
  inferType(node) {
    const types = {
      StringLiteral: 'string',
      TemplateLiteral: 'string',
      NumericLiteral: 'number',
      BooleanLiteral: 'boolean',
      NullLiteral: 'null',
      ArrayExpression: 'array',
      ObjectExpression: 'object',
    };
    return types[node?.type] ?? 'unknown';
  }

  /**
   * Check if name is capitalized (likely a component)
   */
  isCapitalized(name) {
    return /^\p{Lu}/u.test(name);
  }

  /**
   * Main parse function
   */
  parse(config) {
    const { files, extract, settings = [] } = config;
    const results = {};

    for (const file of files) {
      results[file] = this.parseFile(file, extract, settings);
    }

    return { files: results };
  }
}

/**
 * Main execution
 */
async function main() {
  try {
    // Read configuration from stdin
    const chunks = [];
    for await (const chunk of process.stdin) {
      chunks.push(chunk);
    }
    const input = Buffer.concat(chunks).toString('utf-8');

    if (!input.trim()) {
      throw new Error('No input configuration provided');
    }

    const config = JSON.parse(input);

    if (!config.files || !Array.isArray(config.files)) {
      throw new Error('Invalid configuration: "files" array is required');
    }

    if (!config.extract || !Array.isArray(config.extract)) {
      config.extract = ['components', 'state', 'conditionals', 'handlers', 'imports'];
    }

    const parser = new TypeScriptParser();
    const results = parser.parse(config);

    // Output results - to file if specified, otherwise stdout
    const output = JSON.stringify(results);
    if (config.outputFile) {
      writeFileSync(config.outputFile, output, 'utf-8');
      console.log('OK');  // Signal success
    } else {
      console.log(output);
    }
    process.exit(0);
  } catch (error) {
    console.error(`Fatal error: ${error.message}`, { file: 'stderr' });
    process.exit(1);
  }
}

// Run if executed directly
if (process.argv[1] && import.meta.url === pathToFileURL(realpathSync(process.argv[1])).href) {
  main();
}

export { TypeScriptParser };
