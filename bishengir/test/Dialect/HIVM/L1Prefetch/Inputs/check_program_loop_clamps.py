from pathlib import Path
import subprocess,sys
path,opt=sys.argv[1:];original=Path(path).read_text()
def check(source,reason=None):
 p=subprocess.run([opt,'--l1-prefetch-analyze=ordinary-auto-blockify=true'],input=source,text=True,capture_output=True)
 assert p.returncode==0,p.stderr
 if reason:assert 'l1_prefetch_ps.reject_reason = "'+reason+'"' in p.stdout,p.stdout
 else:
  assert 'l1_prefetch_ps.accepted' in p.stdout,p.stdout
  n=subprocess.run([opt,'--l1-prefetch-normalize'],input=p.stdout,text=True,capture_output=True)
  assert n.returncode==0,n.stderr
check(original)
check(original.replace('arith.maxsi %6, %c0','arith.maxsi %c0, %6').replace('arith.minsi %7, %c8192','arith.minsi %c8192, %7'))
check(original.replace('arith.maxsi %6, %c0','arith.minsi %6, %c8192').replace('arith.minsi %7, %c8192','arith.maxsi %7, %c0'))
source=original.replace('    %c0 =','    %negative = arith.constant -1 : index\n    %c0 =',1).replace('arith.maxsi %6, %c0','arith.maxsi %6, %negative')
check(source,'program_unproved_live_rectangle')
source=original.replace('    %c0 =','    %tooLarge = arith.constant 8193 : index\n    %c0 =',1).replace('arith.maxsi %6, %c0','arith.minsi %6, %tooLarge').replace('arith.minsi %7, %c8192','arith.maxsi %7, %c0')
check(source,'program_unproved_live_rectangle')
print('PASS explicit signed clamp bounds, swapped operands, and negative twins')
