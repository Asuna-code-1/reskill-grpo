from concurrent.futures import ThreadPoolExecutor
import unittest
from examples.search.retriever.request_batcher import BatchedRetriever
class Native:
    topk=3
    def __init__(self): self.calls=[]; self.fail=False
    def batch_search(self,queries,num,return_score):
        self.calls.extend((q,num) for q in queries)
        if self.fail: raise ValueError("backend failure")
        return [[{"contents":q+str(i)} for i in range(num)] for q in queries], [[float(i) for i in range(num)] for q in queries]
class Tests(unittest.TestCase):
    def test_concurrent_exact_keys(self):
        n=Native(); b=BatchedRetriever(n)
        try:
            with ThreadPoolExecutor(max_workers=32) as pool:
                values=list(pool.map(lambda i:b.search(str(i%4),return_score=True),range(32)))
            self.assertEqual(len(n.calls),4)
            for i,(docs,scores) in enumerate(values):
                self.assertEqual(docs[0]['contents'],str(i%4)+'0'); self.assertEqual(scores,[0.,1.,2.])
            values[0][0][0]['contents']='mutated'
            self.assertEqual(b.search('0')[0]['contents'],'00')
            self.assertEqual(len(b.search('0',num=1)),1)
            self.assertEqual(len(n.calls),5)
        finally:b.close()
    def test_retry_and_bounded_cache(self):
        n=Native(); b=BatchedRetriever(n,cache_size=1)
        try:
            n.fail=True
            with self.assertRaisesRegex(ValueError,'backend failure'):b.search('a')
            n.fail=False; b.search('a'); b.search('b'); b.search('a')
            self.assertEqual(len(n.calls),4); self.assertEqual(len(b.cache),1)
        finally:b.close()
    def test_worker_initialization_error(self):
        def fail():raise RuntimeError('initialization failure')
        with self.assertRaisesRegex(RuntimeError,'initialization failure'):BatchedRetriever(Native(),worker_init=fail)
