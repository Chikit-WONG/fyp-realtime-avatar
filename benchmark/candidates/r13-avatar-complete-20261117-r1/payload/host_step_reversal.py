import ast

class RemoveObserver(ast.NodeTransformer):

    def visit_Import(self, node):
        return None if any((a.asname == '_fyp_host_step' for a in node.names)) else node

    def visit_Expr(self, node):
        if isinstance(node.value, ast.Call) and ast.unparse(node.value.func).startswith('_fyp_host_step.'):
            return None
        return self.generic_visit(node)

    def visit_Assign(self, node):
        if isinstance(node.targets[0], ast.Name) and node.targets[0].id == '_fyp_host_trace':
            return None
        return self.generic_visit(node)

    def visit_Try(self, node):
        if any((isinstance(h, ast.ExceptHandler) and h.name == '_fyp_host_error' for h in node.handlers)):
            out = []
            for n in node.body:
                x = self.visit(n)
                if isinstance(x, list):
                    out.extend(x)
                elif x is not None:
                    out.append(x)
            return out
        return self.generic_visit(node)

    def visit_FunctionDef(self, node):
        if node.name == '_denoise_one_step':
            indices = [i for i, x in enumerate(node.args.kwonlyargs) if x.arg == '_fyp_phase_scope']
            for i in reversed(indices):
                del node.args.kwonlyargs[i]
                del node.args.kw_defaults[i]
        return self.generic_visit(node)

    def visit_Call(self, node):
        node.keywords = [x for x in node.keywords if x.arg != '_fyp_phase_scope']
        return self.generic_visit(node)
