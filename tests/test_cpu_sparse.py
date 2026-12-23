"""New bounded synthetic regression tests, not historical research results."""
import unittest,tempfile
from pathlib import Path
import numpy as np
from pufferfly.artifact import GraphArrays,GraphArtifact,write_artifact
from pufferfly.backends.cpu_sparse import CpuSparseBackend
from pufferfly.config import BrainConfig
from pufferfly.sensory import SensoryDrive
from pufferfly.roles import Role

def graph():
    return GraphArrays(np.arange(4,dtype=np.uint64),
        np.array([0,2,4,5,5],dtype=np.uint64),
        np.array([1,2,2,3,0],dtype=np.uint32),
        np.array([4,3,2,5,1],dtype=np.uint32),
        np.array([1,-1,1,0],dtype=np.int8),
        np.array([int(Role.ATTRACT_LEFT),int(Role.ATTRACT_RIGHT),int(Role.MOTOR_LEFT),int(Role.MOTOR_RIGHT)],dtype=np.uint32))
def scalar_propagate(g,spikes):
    d=np.zeros(g.n,dtype=np.int32)
    for i in range(g.n):
        if spikes[i]:
            for k in range(int(g.row_ptr[i]),int(g.row_ptr[i+1])):
                d[int(g.post[k])]+=int(g.nt_sign[i])*int(g.weight[k])
    return d
class TestSparse(unittest.TestCase):
    def test_all_synthetic_spike_patterns(self):
        g=graph()
        b=CpuSparseBackend(g)
        for x in range(1<<g.n):
            b.event_delta.fill(0)
            b.spikes[:]=[(x>>i)&1 for i in range(g.n)]
            b._propagate()
            np.testing.assert_array_equal(b.event_delta,scalar_propagate(g,b.spikes))
    def test_determinism_and_reset(self):
        g=graph(); b=CpuSparseBackend(g); c=CpuSparseBackend(g)
        seq=[SensoryDrive(i%2,(i+1)%2,0.,0.) for i in range(20)]
        for s in seq:
            self.assertEqual(b.step(s,world_dt_ms=20.),c.step(s,world_dt_ms=20.))
            for state in ('voltage','syn_current','refractory','spikes','event_delta'):
                np.testing.assert_array_equal(getattr(b,state),getattr(c,state))
        b.reset(); c=CpuSparseBackend(g)
        for state in ('voltage','syn_current','refractory','spikes','event_delta'):
            np.testing.assert_array_equal(getattr(b,state),getattr(c,state))
    def test_graph_artifact_roundtrip(self):
        g=graph()
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'test.pfb'
            write_artifact(p,g,{'synthetic':True})
            a=GraphArtifact.open(p)
            self.assertEqual((a.n,a.e),(4,5))
            self.assertTrue(a.metadata['synthetic'])
            for attr in ('neuron_ids','row_ptr','post','weight','nt_sign','role_flags'):
                np.testing.assert_array_equal(getattr(g,attr),getattr(a,attr))
            with self.assertRaises(FileExistsError):write_artifact(p,g)
    def test_invalid_graph(self):
        g=graph();g.post[0]=99
        with self.assertRaises(ValueError):CpuSparseBackend(g)
    def test_event_budget(self):
        b=CpuSparseBackend(graph(),config=BrainConfig(max_event_edges_per_substep=1))
        b.spikes[:]=[True,False,False,False]
        with self.assertRaises(RuntimeError):b._propagate()
        self.assertEqual(b.telemetry()['guard_triggered']['type'],'max_event_edges_per_substep')
        self.assertEqual(int(b.event_delta.sum()),0)
    def test_high_degree_chunked_accumulation(self):
        n=2; edges=65537
        g=GraphArrays(np.arange(n,dtype=np.uint64), np.array([0,edges,edges],dtype=np.uint64),np.ones(edges,dtype=np.uint32),np.ones(edges,dtype=np.uint32),np.array([1,-1],dtype=np.int8),np.zeros(n,dtype=np.uint32))
        b=CpuSparseBackend(g); b.spikes[:]=[True,False]; b._propagate()
        np.testing.assert_array_equal(b.event_delta,scalar_propagate(g,b.spikes))
    def test_nonintegral_world_step_rejected(self):
        b=CpuSparseBackend(graph())
        with self.assertRaises(ValueError): b.step(SensoryDrive(0,0,0,0),world_dt_ms=.7)
if __name__=='__main__':unittest.main()
