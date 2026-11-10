import ast
class RemoveColourObserver(ast.NodeTransformer):
 def visit_Import(self,n):return None if any(x.asname=='_fyp_colour' for x in n.names) else n
 def visit_Expr(self,n):
  if isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and isinstance(n.value.func.value,ast.Name) and n.value.func.value.id=='_fyp_colour':return None
  return self.generic_visit(n)
 def visit_With(self,n):
  if len(n.items)==1 and isinstance(n.items[0].context_expr,ast.Call) and ast.unparse(n.items[0].context_expr.func)=='_fyp_colour.observe':return [self.visit(x) for x in n.body]
  return self.generic_visit(n)
 def visit_If(self,n):
  if len(n.body)==1 and isinstance(n.body[0],ast.Assign) and ast.unparse(n.body[0].targets[0])=="_fyp_trace['rank']":return None
  return self.generic_visit(n)
