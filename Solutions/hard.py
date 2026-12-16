import collections, heapq
from typing import Optional
from collections import defaultdict
from collections import deque

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

    def __str__(self):
        vals = []
        curr = self
        while curr:
            vals.append(str(curr.val))
            curr = curr.next
        return "[" + " -> ".join(vals) + "]"

class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right

class MedianFinder:
    def __init__(self):
        self.left = [] # Max Heap
        self.right = [] # Min Heap

    def addNum(self, num: int) -> None:
        if self.right == []:
            heapq.heappush(self.right, num)

        elif num > self.right[0]:
            heapq.heappush(self.right, num)

        else:
            heapq.heappush(self.left, -num)

        if len(self.left) - len(self.right) > 1:
            # Left side is greater so Max Heap is bigger
            # Pop the biggest from max heap 
            elem = -heapq.heappop(self.left)

            # Append to min heap
            heapq.heappush(self.right, elem)

        elif len(self.right) - len(self.left) > 1:
            # Right side is greater so Min Heap is bigger
            # Pop the smallest from min heap 
            elem = heapq.heappop(self.right)

            # Append to max heap
            heapq.heappush(self.left, -elem)

    def findMedian(self) -> float:
        if len(self.left) == len(self.right):
            return (self.right[0] - self.left[0]) / 2
        elif len(self.left) > len(self.right):
            return -self.left[0]
        else:
            return self.right[0]

class TrieNode:
    def __init__(self):
        self.children = {}
        self.word = False

    def addWord(self, word):
        crr = self
        for c in word:
            if c not in crr.children:
                crr.children[c] = TrieNode()

            crr = crr.children[c]

        crr.word = True

class Solution:
    def trap(self, height: list[int]) -> int:
        pre, suf, res = 0, 0, 0
        prefix, suffix = [], []

        for p in height: 
            pre = max(pre, p)
            prefix.append(pre)

        for s in height[::-1]:
            suf = max(suf, s)
            suffix.append(suf)
        suffix = suffix[::-1]

        for i in range(len(height)):
            water = min(prefix[i], suffix[i]) - height[i]
            res += water

        return res 
    
    def trap_2pointer(self, height: list[int]) -> int:
        if not height:
            return 0

        l, r = 0, len(height)-1
        l_max, r_max = height[l], height[r]
        res = 0

        while l < r:
            if l_max < r_max:
                l += 1
                l_max = max(l_max, height[l])
                res += l_max - height[l]
            else:
                r -= 1
                r_max = max(r_max, height[r])
                res += r_max - height[r]
        
        return res 
    
    def largestRectangleArea(self, heights: list[int]) -> int:
        maxArea = 0
        stack = []
        
        for i, h in enumerate(heights):
            start = i
            while stack and stack[-1][1] > h:
                index, height = stack.pop()
                maxArea = max(maxArea, height * (i - index))
                start = index

            stack.append((start, h))

        for i, h in stack:
            maxArea = max(maxArea, h * (len(heights) - i))

        return maxArea
    
    def minWindow(self, s: str, t: str) -> str:
        if t == "":
            return ""

        countT, window = {}, {}

        for c in t:
            countT[c] = 1 + countT.get(c, 0)
        
        have, need = 0, len(countT)
        res, resLen = [-1, -1], float("infinity")
        l = 0

        for r in range(len(s)):
            c = s[r]
            window[c] = 1 + window.get(c, 0)

            if c in countT and window[c] == countT[c]:
                have += 1

            while have == need:
                if (r - l + 1) < resLen:
                    res = [l, r]
                    resLen = (r - l + 1)

                window[s[l]] -= 1
                if s[l] in countT and window[s[l]] < countT[s[l]]:
                    have -= 1
                l += 1

        l, r = res
        return s[l:r+1] if resLen != float("infinity") else ""

    def maxSlidingWindow(self, nums: list[int], k: int) -> list[int]:
        res = []
        l = r = 0
        q = collections.deque()

        while r < len(nums):
            while q and nums[q[-1]] < nums[r]:
                q.pop()
            q.append(r)

            if l > q[0]:
                q.popleft()

            if (r + 1) >= k:
                res.append(nums[q[0]])
                l += 1

            r += 1

        return res 

    def mergeTwoLists(self, l1: Optional[ListNode], l2: Optional[ListNode]) -> Optional[ListNode]:
        dummy = ListNode(-1)
        tail = dummy 

        while l1 and l2:
            if l1.val < l2.val:
                tail.next = l1
                l1 = l1.next
            else:
                tail.next = l2
                l2 = l2.next

            tail = tail.next

        if l1:
            tail.next = l1
        elif l2:
            tail.next = l2

        return dummy.next
    
    def mergeKLists(self, lists: list[Optional[ListNode]]) -> Optional[ListNode]:
        if not lists or len(lists) == 0:
            return None

        while len(lists) > 1:
            mergedLists = []

            for i in range(0, len(lists), 2):
                l1 = lists[i]
                l2 = lists[i+1] if (i + 1) < len(lists) else None
                mergedLists.append(self.mergeList(l1, l2))
            lists = mergedLists

        return lists[0]

    def mergeList(self, l1, l2):
        dummy = ListNode()
        tail = dummy

        while l1 and l2:
            if l1.val < l2.val:
                tail.next = l1
                l1 = l1.next
            else:
                tail.next = l2
                l2 = l2.next
            tail = tail.next

        if l1:
            tail.next = l1
        if l2:
            tail.next = l2
        return dummy.next
    
    def reverseKGroup(self, head: Optional[ListNode], k: int) -> Optional[ListNode]:
        dummy = ListNode(0, head)
        groupPrev = dummy

        while True:
            kth = self.getK(groupPrev, k)
            if not kth:
                break
            groupNext = kth.next

            prev, curr = kth.next, groupPrev.next
            while curr != groupNext:
                tmp = curr.next
                curr.next = prev
                prev = curr
                curr = tmp

            tmp = groupPrev.next
            groupPrev.next = kth
            groupPrev = tmp

        return dummy.next

    def getK(self, curr, k):
        while curr and k > 0:
            curr = curr.next
            k -= 1
        return curr

    def findMedianSortedArrays(self, nums1: list[int], nums2: list[int]) -> float:
        A, B = nums1, nums2
        total = len(A) + len(B)
        half = (total + 1) // 2

        if len(A) > len(B):
            A, B = B, A
        
        l, r = 0, len(A) - 1

        while True:
            i = (l + r) // 2
            j = half - i - 2

            ALeft = A[i] if i >= 0 else float('-infinity')
            ARight = A[i + 1] if (i + 1) < len(A) else float('infinity')
            BLeft = B[j] if j >= 0 else float('-infinity')
            BRight = B[j + 1] if (j + 1) < len(B) else float('infinity')

            if ALeft <= BRight and BLeft <= ARight:
                if total % 2:
                    return max(ALeft, BLeft)
                return (max(ALeft, BLeft) + min(ARight, BRight)) / 2
            elif ALeft > BRight:
                r = i - 1
            else:
                l = i + 1

    def maxPathSum(self, root: Optional[TreeNode]) -> int:
        res = [root.val]

        def dfs(crr):
            if not crr:
                return 0

            leftMax = max(dfs(crr.left), 0)
            rightMax = max(dfs(crr.right), 0)

            res[0] = max(res[0], crr.val + leftMax + rightMax)
            return crr.val + max(leftMax, rightMax)

        dfs(root)
        return res[0]

class Codec:
    # DFS
    # Encodes a tree to a single string.
    def serialize(self, root: Optional[TreeNode]) -> str:
        tree = []

        def DFS(crr):
            if not crr:
                tree.append('N')
                return 

            tree.append(f"{crr.val}")
            DFS(crr.left)
            DFS(crr.right)

        DFS(root)
        return ",".join(tree)
        
    # Decodes your encoded data to tree.
    def deserialize(self, data: str) -> Optional[TreeNode]:
        tree = data.split(",")
        self.i = 0
        
        def dfs():
            if tree[self.i] == 'N':
                self.i += 1
                return None

            node = TreeNode(int(tree[self.i]))
            self.i += 1

            node.left = dfs()
            node.right = dfs()

            return node
        
        return dfs()

    # BFS
    # Encodes a tree to a single string.
    def serialize(self, root: Optional[TreeNode]) -> str:

        def bfs(root):
            if not root:
                return ""

            queue = collections.deque([root])
            visited = []

            while queue:
                for i in range(len(queue)):
                    node = queue.popleft()

                    if node:
                        queue.append(node.left)
                        queue.append(node.right)
                        visited.append(str(node.val))
                    else:
                        visited.append("N")

            return ",".join(visited) 
        
        return bfs(root)
        
    # Decodes your encoded data to tree.
    def deserialize(self, data: str) -> Optional[TreeNode]:
        if data == "":
            return None

        tree = data.split(",")

        def build(tree):
            root = TreeNode(int(tree[0]))
            queue = collections.deque([root])

            i = 1
            n = len(tree)

            while queue and i < n:
                node = queue.popleft()

                if i < n:
                    if tree[i] != 'N':
                        node.left = TreeNode(int(tree[i]))
                        queue.append(node.left)
                    else:
                        node.left = None
                    
                    i += 1
                    
                if i < n:
                    if tree[i] != 'N':
                        node.right = TreeNode(int(tree[i]))
                        queue.append(node.right)
                    else:
                        node.right = None

                    i += 1

            return root
        return build(tree)

    def solveNQueens(self, n: int) -> list[list[str]]:
        col = set()
        posD = set() # (r + c)
        negD = set() # (r - c)

        res = []
        board = [["."] * n for i in range(n)]

        def backtrack(r):
            if r == n:
                copy = ["".join(row) for row in board]
                res.append(copy)
                return

            for c in range(n):
                if c in col or (r + c) in posD or (r - c) in negD:
                    continue 

                col.add(c)
                posD.add(r + c)
                negD.add(r - c)
                board[r][c] = "Q"

                backtrack(r + 1)

                col.remove(c)
                posD.remove(r + c)
                negD.remove(r - c)
                board[r][c] = "."

        backtrack(0)
        return res 

    def ladderLength(self, beginWord: str, endWord: str, wordList: list[str]) -> int:
        if endWord not in wordList:
            return 0

        neighbors = collections.defaultdict(list)
        wordList.append(beginWord)

        for word in wordList:
            for j in range(len(word)):
                pattern = word[:j] + "*" + word[j + 1:]
                neighbors[pattern].append(word)

        visit = set([beginWord])
        queue = deque([beginWord])
        res = 1

        while queue:
            for i in range(len(queue)):
                word = queue.popleft()
                if word == endWord:
                    return res

                for j in range(len(word)):
                    pattern = word[:j] + "*" + word[j + 1:]
                    for neighborWord in neighbors[pattern]:
                        if neighborWord not in visit:
                            visit.add(neighborWord)
                            queue.append(neighborWord)

            res += 1
        return 0

    def findWords(self, board: list[list[str]], words: list[str]) -> list[str]:
            root = TrieNode()
            for word in words:
                root.addWord(word)
    
            rows, cols = len(board), len(board[0])
            res, visit = set(), set()
    
            def dfs(r, c, node, word):
                if (r >= rows or r < 0 or c >= cols or c < 0 or 
                  board[r][c] not in node.children or (r, c) in visit):
                    return  
    
                visit.add((r, c))
                node = node.children[board[r][c]]
                word += board[r][c]
    
                if node.word:
                    res.add(word)
    
                dfs(r+1, c, node, word)
                dfs(r-1, c, node, word)
                dfs(r, c+1, node, word)
                dfs(r, c-1, node, word)
    
                visit.remove((r, c))
    
            for r in range(rows):
                for c in range(cols):
                    dfs(r, c, root, "")
    
            return list(res)

ans = Solution()
print(ans.maxSlidingWindow([1,2,1,0,4,2,6], 3))