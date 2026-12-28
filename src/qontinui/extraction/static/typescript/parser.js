#!/usr/bin/env node

import { readFileSync, realpathSync, writeFileSync } from 'fs';
import { pathToFileURL } from 'url';
import { parse as babelParse } from '@babel/parser';
import traverse from '@babel/traverse';
import ts from 'typescript';

const REQUEST_METHODS = new Set(['get', 'post', 'put', 'patch', 'delete', 'head', 'options']);

// Calls that give a component made from the function they get
const COMPONENT_WRAPPERS = new Set(['memo', 'forwardRef', 'observer']);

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
 * - JSX element hierarchy
 */

class TypeScriptParser {
  constructor() {
    this.results = {};
  }

  /**
   * Parse a single file and extract all relevant information
   */
  parseFile(filePath, extractTypes) {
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
      };

      let currentComponent = null;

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
          if (source === 'next/link' || source === 'next/navigation' || source === 'react-router-dom') {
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
            currentComponent = component;
          }
        },

        'ArrowFunctionExpression|FunctionExpression'(path) {
          if (!extractTypes.includes('components')) return;

          // Check if this is assigned to a variable or is the default export
          const { parent } = self.skipComponentWrappers(path);
          if (parent.type === 'VariableDeclarator' ||
              parent.type === 'ExportDefaultDeclaration') {
            const component = path.isArrowFunctionExpression() ?
              self.extractArrowComponent(path) : self.extractFunctionComponent(path);
            if (component) {
              fileResult.components.push(component);
              currentComponent = component;
            }
          }
        },

        // Extract class components
        ClassDeclaration(path) {
          if (!extractTypes.includes('components')) return;

          const component = self.extractClassComponent(path);
          if (component) {
            fileResult.components.push(component);
            currentComponent = component;
          }
        },

        // Extract React hooks (useState, useReducer, useContext, etc.)
        CallExpression(path) {
          const calleeName = self.getCalleeName(path.node.callee);

          // Extract state hooks
          if (extractTypes.includes('state')) {
            const hookCall = self.extractHookCall(path);
            if (hookCall) {
              fileResult.hook_calls.push(hookCall);
            }

            if (calleeName === 'useState' || calleeName === 'useReducer' ||
                calleeName === 'useContext' || calleeName === 'useRef' ||
                calleeName === 'useMemo' || calleeName === 'useCallback') {
              const stateVar = self.extractHook(path, calleeName);
              if (stateVar) {
                fileResult.state_variables.push(stateVar);
              }
            }
          }

          // Extract event handlers
          if (extractTypes.includes('handlers')) {
            // Look for common event handler patterns
            if (path.parent.type === 'JSXExpressionContainer' &&
                path.parentPath.parent.type === 'JSXAttribute') {
              const attrName = self.getJSXAttributeName(path.parentPath.parent);
              if (attrName.startsWith('on')) {
                const handler = self.extractEventHandler(path, attrName);
                if (handler) {
                  fileResult.event_handlers.push(handler);
                }
              }
            }
          }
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
              if (elementName === 'Link' && navigationImports.has('Link')) {
                // This is a Next.js or React Router Link
                const hrefProp = element.props.find(p => p.name === 'href');
                if (hrefProp && typeof hrefProp.value === 'string' && hrefProp.value.startsWith('/')) {
                  fileResult.navigation_links.push({
                    type: 'link',
                    target: hrefProp.value,
                    line: element.line,
                    component: currentComponent?.name || null,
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
                    component: currentComponent?.name || null,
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
            const conditional = {
              condition: self.getConditionString(path.node.left),
              line: path.node.loc?.start.line || 0,
              pattern: 'AND',
              renders: self.getRenderedComponents(path.node.right),
            };
            fileResult.conditional_renders.push(conditional);
          }
        },

        ConditionalExpression(path) {
          if (!extractTypes.includes('conditionals')) return;

          // Detect ternary operator: condition ? <A /> : <B />
          if (self.isJSXExpression(path.node.consequent) ||
              self.isJSXExpression(path.node.alternate)) {
            const conditional = {
              condition: self.getConditionString(path.node.test),
              line: path.node.loc?.start.line || 0,
              pattern: 'TERNARY',
              renders_true: self.getRenderedComponents(path.node.consequent),
              renders_false: self.getRenderedComponents(path.node.alternate),
            };
            fileResult.conditional_renders.push(conditional);
          }
        },

        IfStatement(path) {
          if (!extractTypes.includes('conditionals')) return;

          // Detect early returns: if (condition) return <Component />
          if (path.node.consequent.type === 'ReturnStatement' &&
              self.isJSXExpression(path.node.consequent.argument)) {
            const conditional = {
              condition: self.getConditionString(path.node.test),
              line: path.node.loc?.start.line || 0,
              pattern: 'EARLY_RETURN',
              renders: self.getRenderedComponents(path.node.consequent.argument),
            };
            fileResult.conditional_renders.push(conditional);
          }
        },
      });

      const components = new Set(fileResult.components.map(component => component.name));
      for (const [info, path] of defaultExports) {
        info.component = self.findComponent(path, components);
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
   * The outermost path that is the same component as the given function, with a type
   * added to it or in calls such as `memo(...)`
   */
  skipComponentWrappers(path) {
    let value = this.wrapType(path);
    while (value.parentPath.isCallExpression() && value.listKey === 'arguments' &&
           COMPONENT_WRAPPERS.has(this.getCalleeName(value.parent.callee))) {
      value = this.wrapType(value.parentPath);
    }
    return value;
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
    const name = path.isClass() ? this.className(path) : this.functionName(path);
    return new Set(components.has(name) ? [name] : []);
  }

  /**
   * The name a class is declared under, or null
   */
  className(path) {
    return path.node.id?.name ??
           (path.parent.type === 'ExportDefaultDeclaration' ? 'default' : null);
  }

  /**
   * Extract function component information
   */
  extractFunctionComponent(path) {
    const name = this.functionName(path);
    if (!name) return null;

    // Check if it returns JSX
    let returnsJSX = false;
    const self = this;
    path.traverse({
      ReturnStatement(returnPath) {
        if (self.isJSXExpression(returnPath.node.argument)) {
          returnsJSX = true;
          returnPath.stop();
        }
      },
    });

    if (!returnsJSX && !this.isCapitalized(name)) return null;

    const props = this.extractProps(path.node.params);
    const children = this.extractChildComponents(path);

    return {
      name,
      type: 'function',
      line: path.node.loc?.start.line || 0,
      props,
      children,
      returns_jsx: returnsJSX,
    };
  }

  /**
   * Extract arrow function component information
   */
  extractArrowComponent(path) {
    const name = this.functionName(path);
    if (!name) return null;

    let returnsJSX = false;
    const self = this;

    // Check direct JSX return
    if (this.isJSXExpression(path.node.body)) {
      returnsJSX = true;
    } else {
      // Check for JSX in return statements
      path.traverse({
        ReturnStatement(returnPath) {
          if (self.isJSXExpression(returnPath.node.argument)) {
            returnsJSX = true;
            returnPath.stop();
          }
        },
      });
    }

    if (!returnsJSX && !this.isCapitalized(name)) return null;

    const props = this.extractProps(path.node.params);
    const children = this.extractChildComponents(path);

    return {
      name,
      type: 'arrow_function',
      line: path.node.loc?.start.line || 0,
      props,
      children,
      returns_jsx: returnsJSX,
    };
  }

  /**
   * Extract class component information
   */
  extractClassComponent(path) {
    const name = this.className(path);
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
   * The name a function is defined under, or null for an anonymous one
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
   * Extract the fetch and axios calls inside a function.
   * The method is null when the code does not write it out.
   */
  extractRequests(path) {
    const requests = [];
    const self = this;

    const methodOf = options => {
      if (!options) return 'GET';
      if (options.type !== 'ObjectExpression') return null;
      const method = self.getObjectProperty(options, 'method');
      if (method) return method.type === 'StringLiteral' ? method.value.toUpperCase() : null;
      return options.properties.some(prop => prop.type === 'SpreadElement') ? null : 'GET';
    };

    path.traverse({
      CallExpression(callPath) {
        const { callee, arguments: args } = callPath.node;
        const request = { line: callPath.node.loc?.start.line || 0 };

        if (callee.type === 'Identifier' && (callee.name === 'fetch' || callee.name === 'axios')) {
          request.caller = callee.name;
          if (args[0]?.type === 'ObjectExpression') {
            request.url = self.getStringOrSource(self.getObjectProperty(args[0], 'url'));
            request.method = methodOf(args[0]);
          } else {
            request.url = self.getStringOrSource(args[0]);
            request.method = methodOf(args[1]);
          }
        } else if (callee.type === 'MemberExpression' && !callee.computed &&
                   callee.object.name === 'axios' && REQUEST_METHODS.has(callee.property.name)) {
          request.caller = 'axios';
          request.url = self.getStringOrSource(args[0]);
          request.method = callee.property.name.toUpperCase();
        } else {
          return;
        }
        requests.push(request);
      },
    });

    return requests;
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
   * Extract hook information
   */
  extractHook(path, hookName) {
    const parent = path.parent;

    let varName = null;
    let setterName = null;
    let initialValue = null;

    // Handle destructured assignment: const [state, setState] = useState(...)
    if (parent.type === 'VariableDeclarator' && parent.id.type === 'ArrayPattern') {
      const elements = parent.id.elements;
      varName = elements[0]?.name || null;
      setterName = elements[1]?.name || null;
    } else if (parent.type === 'VariableDeclarator' && parent.id.type === 'Identifier') {
      // Handle non-destructured: const ref = useRef(...)
      varName = parent.id.name;
    }

    // Extract initial value
    if (path.node.arguments.length > 0) {
      initialValue = this.getValueString(path.node.arguments[0]);
    }

    return {
      name: varName,
      setter: setterName,
      hook: hookName,
      line: path.node.loc?.start.line || 0,
      initial_value: initialValue,
      type: this.inferType(initialValue),
    };
  }

  /**
   * Extract event handler information
   */
  extractEventHandler(path, eventName) {
    const handler = {
      event: eventName.replace(/^on/, '').toLowerCase(),
      line: path.node.loc?.start.line || 0,
      state_changes: [],
    };
    const self = this;

    // Try to get handler name
    if (path.node.type === 'Identifier') {
      handler.name = path.node.name;
    } else if (path.node.type === 'ArrowFunctionExpression' ||
               path.node.type === 'FunctionExpression') {
      handler.name = 'inline';

      // Look for state setter calls inside the handler
      path.traverse({
        CallExpression(callPath) {
          const calleeName = self.getCalleeName(callPath.node.callee);
          if (calleeName && calleeName.startsWith('set')) {
            handler.state_changes.push(calleeName);
          }
        },
      });
    } else if (path.node.type === 'CallExpression') {
      handler.name = this.getCalleeName(path.node.callee);
    }

    return handler;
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
   * Get condition as string
   */
  getConditionString(node) {
    if (!node) return '';

    if (node.type === 'Identifier') {
      return node.name;
    } else if (node.type === 'MemberExpression') {
      return `${this.getConditionString(node.object)}.${node.property.name}`;
    } else if (node.type === 'UnaryExpression') {
      return `${node.operator}${this.getConditionString(node.argument)}`;
    } else if (node.type === 'BinaryExpression' || node.type === 'LogicalExpression') {
      return `${this.getConditionString(node.left)} ${node.operator} ${this.getConditionString(node.right)}`;
    }

    return 'complex_condition';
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
   * Infer type from initial value
   */
  inferType(value) {
    if (value === null) return 'unknown';
    if (value === 'true' || value === 'false') return 'boolean';
    if (value === '[]') return 'array';
    if (value === '{}') return 'object';
    if (value === 'null') return 'null';
    if (!isNaN(Number(value))) return 'number';
    return 'string';
  }

  /**
   * Check if name is capitalized (likely a component)
   */
  isCapitalized(name) {
    return name && name[0] === name[0].toUpperCase();
  }

  /**
   * Main parse function
   */
  parse(config) {
    const { files, extract } = config;
    const results = {};

    for (const file of files) {
      results[file] = this.parseFile(file, extract);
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
