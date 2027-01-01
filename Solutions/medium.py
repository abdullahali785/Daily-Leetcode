import math, collections, heapq, deque
from typing import Optional
from collections import Counter, defaultdict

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
    
class Node:
    def __init__(self, x: int, next: 'Node' = None, random: 'Node' = None):
        self.val = int(x)
        self.next = next
        self.random = random

class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right

class nodeDouble:
    def __init__(self, key, val):
        self.key, self.val = key, val
        self.prev = self.next = None
    
class MinStack:
    def __init__(self):
        self.stack = []
        self.minStack = []

    def push(self, val: int) -> None:
        self.stack.append(val)
        minElem = min(val, self.minStack[-1] if self.minStack else val)
        self.minStack.append(minElem)

    def pop(self) -> None:
        self.stack.pop()
        self.minStack.pop()

    def top(self) -> int:
        return self.stack[-1]

    def getMin(self) -> int:
        return self.minStack[-1]
    
class LRUCache:
    def __init__(self, capacity: int):
        self.cap = capacity
        self.cache = {}

        # left = LRU, right = Recent
        self.left, self.right = Node(0, 0), Node(0, 0)
        self.left.next, self.right.prev = self.right, self.left

    # Remove from left
    def remove(self, node):
        prev, nxt = node.prev, node.next
        prev.next, nxt.prev = nxt, prev

    # Insert at right
    def insert(self, node):
        prev, nxt = self.right.prev, self.right
        prev.next = nxt.prev = node
        node.next, node.prev = nxt, prev

    def get(self, key: int) -> int:
        try:
            value = self.cache[key]
            self.remove(value)
            self.insert(value)
            return value.val
        except:
            return -1

    def put(self, key: int, value: int) -> None:
        if key in self.cache:
            self.remove(self.cache[key])
        self.cache[key] = Node(key, value)
        self.insert(self.cache[key])

        if len(self.cache) > self.cap:
            lru = self.left.next
            self.remove(lru)
            del self.cache[lru.key]

class LRU_Node:
    def __init__(self, key, val):
        self.key, self.val = key, val
        self.next = self.prev = None

class TimeMap:
    def __init__(self):
        self.store = {}

    def set(self, key: str, value: str, timestamp: int) -> None:
        if key not in self.store:
            self.store[key] = []
        self.store[key].append([value, timestamp])

    def get(self, key: str, timestamp: int) -> str:
        res = ""
        values = self.store.get(key, [])
        l, r = 0, len(values) - 1

        while l <= r:
            m = (l + r) // 2

            if values[m][-1] <= timestamp:
                res = values[m][0]
                l = m + 1
            else:
                r = m - 1

        return res

class Twitter:
    def __init__(self):
        self.time = 0
        self.tweets = defaultdict(list) # User ID : [(Time, Tweet ID), ...]
        self.users = defaultdict(set) # User ID : set(IDs of poeple user follows)

    def postTweet(self, userId: int, tweetId: int) -> None:
        self.tweets[userId].append([self.time, tweetId])
        self.time -= 1 

    def getNewsFeed(self, userId: int) -> List[int]:
        res, heap = [], []
        self.users[userId].add(userId)

        for user in self.users[userId]:
            if user in self.tweets:
                index = len(self.tweets[user]) - 1
                time, tweet = self.tweets[user][index]
                heap.append([time, tweet, user, index - 1])

        heapq.heapify(heap)
        while heap and len(res) < 10:
            time, tweet, user, index = heapq.heappop(heap)
            res.append(tweet)

            if index >= 0:
                time, tweet = self.tweets[user][index]
                heapq.heappush(heap, [time, tweet, user, index - 1])

        return res

    def follow(self, followerId: int, followeeId: int) -> None:
        self.users[followerId].add(followeeId)

    def unfollow(self, followerId: int, followeeId: int) -> None:  
        if followeeId in self.users[followerId]: 
            self.users[followerId].remove(followeeId)

class TrieNode:
    def __init__(self):
        self.children = {}
        self.endOfWord = False

class PrefixTree:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, word: str) -> None:
        crr = self.root
        for c in word:
            if c not in crr.children:
                crr.children[c] = TrieNode()

            crr = crr.children[c]

        crr.endOfWord = True

    def search(self, word: str) -> bool:
        crr = self.root
        for c in word:
            if c not in crr.children:
                return False 
            
            crr = crr.children[c]

        return crr.endOfWord

    def startsWith(self, prefix: str) -> bool:
        crr = self.root
        for c in prefix:
            if c not in crr.children:
                return False 
            
            crr = crr.children[c]

        return True 

class WordDictionary:
    def __init__(self):
        self.root = TrieNode()

    def addWord(self, word: str) -> None:
        crr = self.root 
        for c in word:
            if c not in crr.children:
                crr.children[c] = TrieNode()

            crr = crr.children[c]

        crr.endOfWord = True

    def search(self, word: str) -> bool:

        def dfs(j, root):
            crr = root
            
            for i in range(j, len(word)):
                c = word[i] 
                if c == ".":
                    for child in crr.children.values():
                        if dfs(i + 1, child):
                            return True
                    return False

                else:
                    if c not in crr.children:
                        return False
                    crr = crr.children[c]

            return crr.endOfWord

        return dfs(0, self.root)

class Solution:
    def groupAnagrams_sorting(self, strs: list[str]) -> list[list[str]]:
        res = defaultdict(list)
        
        for string in strs:
            sortedS = ''.join(sorted(string))
            res[sortedS].append(string)

        return list(res.values()) 
    
    def groupAnagrams_hashmap(self, strs: list[str]) -> list[list[str]]:
        hashmap = defaultdict(list)

        for string in strs:
            freq = [0] * 26
            for char in string:
                freq[ord(char) - ord('a')] += 1

            hashmap[tuple(freq)].append(string)

        return list(hashmap.values())
    
    def groupAnagrams_frequency(self, strs: list[str]) -> list[list[str]]:
        hashmap = {}

        for string in strs:
            frequency = [0] * 26
            for letter in string:
                frequency[ord(letter) - ord("a")] += 1
            
            if tuple(frequency) not in hashmap:
                hashmap[tuple(frequency)] = []
            hashmap[tuple(frequency)].append(string)

        return list(hashmap.values())

    def topKFrequent(self, nums: list[int], k: int) -> list[int]:
        count = defaultdict(int)
        for num in nums:
            count[num] += 1

        n = len(nums)
        buckets = [[] for i in range(n+1)]

        for num, freq in count.items():
            buckets[freq].append(num)

        res = []
        for i in range(n, 0, -1):
            for num in buckets[i]:
                res.append(num)
                if len(res) == k:
                    return res 
                
    def topKFrequent_bucket(self, nums: list[int], k: int) -> list[int]:
        freq = Counter(nums)
        ans = []
        buckets = [[] for i in range(len(nums) + 1)]

        for num, count in freq.items():
            buckets[count].append(num)

        for i in range(len(buckets) - 1, 0, -1):
            for n in buckets[i]:
                ans.append(n)
                if len(ans) == k:
                    return ans

    def topKFrequent_bucket2(self, nums: list[int], k: int) -> list[int]:    
        count = {}
        freq = [[] for i in range(len(nums) + 1)]

        for n in nums:
            count[n] = 1 + count.get(n, 0)

        for num, count in count.items():
            freq[count].append(num)

        res = []
        for i in range(len(freq) - 1, 0, -1):
            for n in freq[i]:
                res.append(n)
                if len(res) == k:
                    return res
                
    def encode(self, strs: list[str]) -> str:
        res = ""
        for string in strs:
            res += str(len(string)) + "#" + string
        
        return res

    def decode(self, s: str) -> list[str]:
        result, i = [], 0

        while i < len(s):
            j = i
            while s[j] != "#":
                j += 1

            lenght = int(s[i:j])
            result.append(s[j+1 : j + 1 + lenght])
            i = j + 1 + lenght

        return result 
    
    def productExceptSelf(self, nums: list[int]) -> list[int]:
        prefix, sufix, res = [], [], []
        productP, productS = 1, 1
        length = len(nums)

        for i in range(length):
            productP *= nums[i]
            prefix.append(productP)

        for i in range(length-1, -1, -1):
            productS *= nums[i]
            sufix.insert(0, productS)

        for i in range(length):
            if i == 0:
                res.append(sufix[i+1])
            elif i == length - 1:
                res.append(prefix[i-1])
            else:
                product = prefix[i-1] * sufix[i+1]
                res.append(product)

        return res 
    
    def productExceptSelf_lowMemory(self, nums: list[int]) -> list[int]:
        res = [1] * len(nums)
        pre, post = 1, 1

        for i in range(len(nums)):
            res[i] = pre 
            pre *= nums[i]

        for i in range(len(nums) - 1, -1, -1):
            res[i] *= post
            post *= nums[i] 

        return res
    
    def isValidSudoku(self, board: list[list[str]]) -> bool:
        row = [set() for i in range(9)]
        column = [set() for i in range(9)]
        box = [set() for i in range(9)]
        
        for r in range(9):
            for c in range(9):

                cell = board[r][c]
                if cell == ".":
                    continue

                if cell in row[r]:
                    return False
                row[r].add(cell)

                if cell in column[c]:
                    return False
                column[c].add(cell)

                box_index = (r // 3) * 3 + (c // 3)
                if cell in box[box_index]:
                    return False
                box[box_index].add(cell) 

        return True 
    
    def isValidSudoku_defaultdictset(self, board: list[list[str]]) -> bool:
        row, col, cubes = collections.defaultdict(set), collections.defaultdict(set), collections.defaultdict(set)

        for r in range(9):
            for c in range(9):
                if board[r][c] == ".":
                    continue
                if board[r][c] in row[r] or board[r][c] in col[c] or board[r][c] in cubes[(r // 3, c // 3)]:
                    return False 

                row[r].add(board[r][c])
                col[c].add(board[r][c])
                cubes[(r // 3, c // 3)].add(board[r][c])

        return True
    
    def isValidSudoku_set(self, board: list[list[str]]) -> bool:
        rows = defaultdict(set)
        cols = defaultdict(set)
        squares = defaultdict(set)

        for row in range(9):
            for col in range(9):
                if board[row][col] == ".":
                    continue
                
                if (board[row][col] in rows[row] or 
                    board[row][col] in cols[col] or 
                    board[row][col] in squares[(row // 3, col // 3)]):
                    return False

                rows[row].add(board[row][col])
                cols[col].add(board[row][col])
                squares[(row // 3, col // 3)].add(board[row][col])

        return True
    
    def longestConsecutive(self, nums: list[int]) -> int:
        nums = set(nums)
        longest = 0

        for num in nums:
            if num - 1 not in nums:
                count = 0
                while num + count in nums:
                    count += 1

                longest = max(count, longest)
                
        return longest

    def longestConsecutive_set(self, nums: list[int]) -> int:
        numSet = set(nums)
        longest = 0

        for num in nums:
            if num - 1 not in numSet:
                lenght = 0
                while (num + lenght) in numSet:
                    lenght += 1
                longest = max(longest, lenght)

        return longest

    def evalRPN(self, tokens: list[str]) -> int:
        stack = []
        operators = ['+', '-', '*', '/']

        for token in tokens:
            if token not in operators:
                stack.append(token)
                continue

            int1 = int(stack.pop())
            int2 = int(stack.pop())

            if token == "+":
                stack.append(int1 + int2)

            elif token == "-":
                stack.append(int2 - int1)

            elif token == "*":
                stack.append(int1 * int2)

            else:
                stack.append(int2 / int1)

        return int(stack[-1])
    
    def threeSum(self, nums: list[int]) -> list[list[int]]:
        nums.sort()
        res = []

        for i, num in enumerate(nums):
            if i > 0 and num == nums[i-1]:
                continue

            l, r = i + 1, len(nums) - 1
            while l < r:
                total = num + nums[l] + nums[r]
                if total < 0:
                    l += 1
                elif total > 0:
                    r -= 1
                else:
                    res.append([num, nums[l], nums[r]])
                    l += 1
                    while l < r and nums[l] == nums[l-1]:
                        l += 1
                        
        return res
    
    def threeSum_set(self, nums: list[int]) -> list[list[int]]:
        nums = sorted(nums)
        length = len(nums)
        res = set()

        for i in range(length):
            j, k = i + 1, i + 2

            while j < length - 1:
                while k < length:
                    if -nums[i] == nums[j] + nums[k]:
                        res.add((nums[i], nums[j], nums[k]))
                    k += 1
                j += 1
                k = j + 1

        return list(res)
    
    def maxArea(self, heights: list[int]) -> int:
        max_water = 0
        i, j = 0, 1

        while i < len(heights) - 1:
            while j < len(heights):
                water = min(heights[i], heights[j]) * (j - i)
                if water > max_water:
                    max_water = water 
                j += 1

            i += 1
            j = i + 1

        return max_water

    def maxArea_2pointer(self, heights: list[int]) -> int:
        max_water = 0
        i, j = 0, len(heights)-1

        while i < j:
            water = (j - i) * min(heights[i], heights[j])
            max_water = max(max_water, water)
            
            if heights[i] < heights[j]:
                i += 1
            else:
                j -= 1

        return max_water
    
    def generateParenthesis(self, n: int) -> list[str]:
        res = []

        def backtrack(currrent, opening, closing):
            if len(currrent) == 2*n:
                res.append(currrent)
                return 
            if opening < n:
                backtrack(currrent+'(', opening+1, closing)
            if closing < opening: 
                backtrack(currrent+')', opening, closing+1)

        backtrack('', 0, 0)
        return res 
    
    def dailyTemperatures(self, temperatures: list[int]) -> list[int]:
        res = [0] * len(temperatures)
        stack = []

        for i, t in enumerate(temperatures):
            while stack and t > stack[-1][0]:
                stackT, stackI = stack.pop()
                res[stackI] = (i - stackI) 
            stack.append([t, i])

        return res
    
    def carFleet_stack(self, target: int, position: list[int], speed: list[int]) -> int:
        stack = []
        pair = [[p, s] for p, s in zip(position, speed)]

        for p, s in sorted(pair)[::-1]:
            stack.append((target - p) / s)
            if len(stack) >= 2 and stack[-1] <= stack[-2]:
                stack.pop()

        return len(stack)
    
    def carFleet(self, target: int, position: list[int], speed: list[int]) -> int:
        stack = []
        pair = [[p, s] for p, s in zip(position, speed)]

        for p, s in sorted(pair)[::-1]:
            time = (target - p) / s
            if not stack:
                stack.append(time)
                continue
            if time > stack[-1]:
                stack.append(time)
            
        return len(stack)
    
    def maxProfit(self, prices: list[int]) -> int:
        l, r = 0, 1 #Left -> Buy, Right -> Sell
        maxP = 0

        while r < len(prices):
            if prices[r] > prices[l]:
                profit = prices[r] - prices[l]
                maxP = max(maxP, profit)
            else:
                l = r
            r += 1

        return maxP if maxP > 0 else 0

    def lengthOfLongestSubstring(self, s: str) -> int:
        l = 0
        result = 0
        seen = set()

        for r in range(len(s)):
            while s[r] in seen:
                seen.remove(s[l])
                l += 1
            seen.add(s[r])
            result = max(result, r - l + 1)

        return result

    def characterReplacement(self, s: str, k: int) -> int:
        count = {}
        res = 0
        l = 0

        for r in range(len(s)):
            count[s[r]] = 1 + count.get(s[r], 0)

            while ((r - l + 1)) - max(count.values()) > k:
                count[s[l]] -= 1
                l += 1

            res = max(res, (r - l + 1))
        return res  
    
    def checkInclusion(self, s1: str, s2: str) -> bool:
        if len(s1) > len(s2):
            return False 

        l, r = 0, len(s1)
        
        while r < len(s2)+1:
            if sorted(s2[l : r]) == sorted(s1):
                return True 
            else:
                l += 1
                r += 1

        return False 
    
    def checkInclusion_long(self, s1: str, s2: str) -> bool:
        if len(s1) > len(s2):
            return False

        s1Count, s2Count = [0] * 26, [0] * 26
        for i in range(len(s1)):
            s1Count[ord(s1[i]) - ord('a')] += 1
            s2Count[ord(s2[i]) - ord('a')] += 1
            
        matches = 0
        for i in range(26):
            matches += (1 if s1Count[i] == s2Count[i] else 0)

        l = 0
        for r in range(len(s1), len(s2)):
            if matches == 26: 
                return True

            index = ord(s2[r]) - ord('a')
            s2Count[index] += 1
            if s1Count[index] == s2Count[index]:
                matches += 1
            elif s1Count[index] + 1 == s2Count[index]:
                matches -= 1
            
            index = ord(s2[l]) - ord('a')
            s2Count[index] -= 1
            if s1Count[index] == s2Count[index]:
                matches += 1
            elif s1Count[index] - 1 == s2Count[index]:
                matches -= 1
            l += 1

        return matches == 26
    
    def reorderList(self, head: Optional[ListNode]) -> None:
        s, f = head, head.next
        while f and f.next:
            s = s.next
            f = f.next.next

        l2 = s.next
        prev = s.next = None

        while l2:
            temp = l2.next
            l2.next = prev
            prev = l2
            l2 = temp 

        l1, l2 = head, prev
        while l2:
            temp1, temp2 = l1.next, l2.next
            l1.next = l2
            l2.next = temp1
            l1, l2 = temp1, temp2
            
    def removeNthFromEnd(self, head: Optional[ListNode], n: int) -> Optional[ListNode]:
        dummy = ListNode(0, head)
        right = head
        left = dummy 

        while n > 0 and right:
            right = right.next
            n -= 1

        while right:
            left = left.next
            right = right.next

        left.next = left.next.next 
        return dummy.next 
    
    def copyRandomList(self, head: 'Optional[Node]') -> 'Optional[Node]':
        oldToCopy = {None : None}

        cur = head 
        while cur:
            copy = Node(cur.val)
            oldToCopy[cur] = copy
            cur = cur.next
        
        cur = head 
        while cur:
           copy = oldToCopy[cur]
           copy.next = oldToCopy[cur.next]
           copy.random = oldToCopy[cur.random]
           cur = cur.next

        return oldToCopy[head]
    
    def addTwoNumbers(self, l1: Optional[ListNode], l2: Optional[ListNode]) -> Optional[ListNode]:
        res = ListNode()
        crr = res

        carry = 0
        while l1 or l2 or carry:
            v1 = l1.val if l1 else 0
            v2 = l2.val if l2 else 0

            numSum = v1 + v2 + carry
            carry = numSum // 10
            numSum = numSum % 10

            crr.next = ListNode(numSum)
            crr = crr.next
            l1 = l1.next if l1 else None
            l2 = l2.next if l2 else None

        return res.next

    def addTwoNumbers_manual(self, l1: Optional[ListNode], l2: Optional[ListNode]) -> Optional[ListNode]:
        one, two = l1, l2
        num1, num2 = [], []
        
        while one:
            num1.append(one.val)
            one = one.next

        while two:
            num2.append(two.val)
            two = two.next

        num1 = "".join(str(x) for x in num1[::-1])
        num2 = "".join(str(x) for x in num2[::-1])

        sumNum = [int(digit) for digit in str(int(num1) + int(num2))][::-1]
        res = ListNode(0)
        cur = res

        for num in sumNum:
            cur.next = ListNode(num)
            cur = cur.next

        return res.next
    
    def findDuplicate(self, nums: list[int]) -> int:
        for num in nums:
            index = abs(num) -1
            if nums[index] < 0:
                return abs(num)
            nums[index] *= -1

        return -1 

    def findDuplicate_floyds(self, nums: list[int]) -> int:
        slow, fast = 0, 0
        while True:
            slow = nums[slow]
            fast = nums[nums[fast]]

            if slow == fast:
                break
            
        slow2 = 0
        while True:
            slow = nums[slow]
            slow2 = nums[slow2]

            if slow == slow2:
                return slow
    
    def searchMatrix(self, matrix: list[list[int]], target: int) -> bool:
        l, r = 0, len(matrix)-1

        while l <= r:
            m = (l + r) // 2
            if matrix[m][0] > target:
                r = m - 1
            elif matrix[m][-1] < target:
                l = m + 1
            else:
                return self.search(matrix[m], target)
        return False 

    def search(self, nums: list[int], target: int) -> int:
        l, r = 0, len(nums)-1

        while l <= r:
            m = (l + r) // 2
            if nums[m] > target:
                r = m - 1 
            elif nums[m] < target:
                l = m + 1
            else:
                return True
        return False

    def search_rotated(self, nums: list[int], target: int) -> int:
        l, r = 0, len(nums)-1

        while l <= r:
            m = (l + r) // 2

            if nums[m] == target:
                return m

            if nums[l] <= nums[m]:
                # Pivot in right side
                if target > nums[m] or target < nums[l]:
                    l = m + 1
                else:
                    r = m - 1
            else:
                # Pivot in left side
                if target < nums[m] or target > nums[r]:
                    r = m - 1
                else:
                    l = m + 1

        return -1

    def minEatingSpeed(self, piles: list[int], h: int) -> int:
        l, r = 1, max(piles)
        res = r

        while l <= r:
            k = (l + r) // 2

            t = 0
            for pile in piles:
                t += math.ceil(pile / k)

            if t > h:
                l = k + 1
            else:
                res = min(res, k)
                r = k - 1

        return res 
    
    def findMin(self, nums: list[int]) -> int:
        res = nums[0]
        l, r = 0, len(nums)-1
        
        while l <= r:
            if nums[l] < nums[r]:
                return min(res, nums[l])
                
            mid = (l + r) // 2
            res = min(res, nums[mid])

            if nums[l] <= nums[mid]:
                # Search right
                l = mid + 1
            else:
                # Search left
                r = mid - 1

        return res 

    def lowestCommonAncestor1(self, root: TreeNode, p: TreeNode, q: TreeNode) -> TreeNode:
        if p.val < root.val < q.val or q.val < root.val < p.val:
            return root

        if p.val == root.val:
            return p
        elif q.val == root.val:
            return q

        if max(p.val, q.val) < root.val:
            return self.lowestCommonAncestor(root.left, p, q)
        elif min(p.val, q.val) > root.val:
            return self.lowestCommonAncestor(root.right, p, q)

    def lowestCommonAncestor2(self, root: TreeNode, p: TreeNode, q: TreeNode) -> TreeNode:
        if root.val == p.val:
            return p
        elif root.val == q.val:
            return q

        if max(p.val, q.val) < root.val:
            return self.lowestCommonAncestor(root.left, p, q)

        elif min(p.val, q.val) > root.val:
            return self.lowestCommonAncestor(root.right, p, q)

        else:
            return root

    def lowestCommonAncestor3(self, root: TreeNode, p: TreeNode, q: TreeNode) -> TreeNode:
        crr = root

        while crr:
            if p.val > crr.val and q.val > crr.val:
                crr = crr.right
            elif p.val < crr.val and q.val < crr.val:
                crr = crr.left
            else:
                return crr

    def levelOrder(self, root: Optional[TreeNode]) -> list[list[int]]:
        tree = []
        queue = [(root, 0)]
        level = 0
        
        while queue:
            node, lvl = queue.pop()
            level = lvl

            if node:
                queue.append((node.right, level + 1))
                queue.append((node.left, level + 1))
                
                if len(tree) == lvl:
                    tree.append([])
                tree[lvl].append(node.val)

        return tree

    def rightSideView(self, root: Optional[TreeNode]) -> list[int]:
        tree = self.levelOrder(root)
        res = []

        for level in tree:
            res.append(level[-1])

        return res

    def rightSideView(self, root: Optional[TreeNode]) -> list[int]:
        if not root:
            return []

        queue = collections.deque([root])
        view = []

        while queue:
            for i in range(len(queue)):
                node = queue.popleft()

                if node:
                    queue.append(node.left)
                    queue.append(node.right)
                    rightMost = node.val

            view.append(rightMost)

        return view[:-1]

    def goodNodes(self, root: TreeNode) -> int:
        def dfs(crr, maxVal):
            if not crr:
                return 0

            count = 1 if crr.val >= maxVal else 0
            maxVal = max(maxVal, crr.val)

            return count + dfs(crr.left, maxVal) + dfs(crr.right, maxVal)

        return dfs(root, root.val)

    def isValidBST(self, root: Optional[TreeNode]) -> bool:
        
        def dfs(node, limits):
            if not node:
                return True 

            if node.val <= limits[0] or node.val >= limits[1]:
                return False 
            
            return (dfs(node.left, [limits[0], node.val]) and dfs(node.right, [node.val, limits[1]]))

        return dfs(root, [float('-inf'), float('inf')])


    def kthSmallest(self, root: Optional[TreeNode], k: int) -> int:
        stack = []
        current = root
        
        while current or stack:
            while current:
                stack.append(current)
                current = current.left
                
            current = stack.pop()
            if k == 1:
                return current.val

            k -= 1
            current = current.right

    def buildTree(self, preorder: list[int], inorder: list[int]) -> Optional[TreeNode]:
        if not preorder or not inorder:
            return None
        
        root = TreeNode(preorder[0])
        mid = inorder.index(preorder[0])

        root.left = self.buildTree(preorder[1:mid+1], inorder[:mid])
        root.right = self.buildTree(preorder[mid+1:], inorder[mid+1:])

        return root

    def subsets(self, nums: list[int]) -> list[list[int]]:
        res = []
        subset = []

        def dfs(i):
            if i >= len(nums):
                res.append(subset.copy())
                return 

            # Decision to include nums[i]
            subset.append(nums[i])
            dfs(i + 1)

            # Decision not to include nums[i]
            subset.pop()
            dfs(i + 1)

        dfs(0)
        return res

    def combinationSum(self, nums: list[int], target: int) -> list[list[int]]:
        res = []

        def dfs(i, crr, total):
            if total == target:
                res.append(crr.copy())
                return 

            if i >= len(nums) or total > target:
                return 

            # Include choice
            crr.append(nums[i])
            dfs(i, crr, total + nums[i])
            

            # Don't include choice
            crr.pop()
            dfs(i + 1, crr, total)

        dfs(0, [], 0)
        return res

    def combinationSum2(self, candidates: list[int], target: int) -> list[list[int]]:
        candidates.sort()
        res = []

        def dfs(i, crr, total):
            if total == target:
                res.append(crr.copy())
                return

            if i == len(candidates) or total > target:
                return

            crr.append(candidates[i])
            dfs(i+1, crr, total + candidates[i])
            crr.pop()

            while i + 1 < len(candidates) and candidates[i] == candidates[i+1]:
                i += 1
            dfs(i+1, crr, total)

        dfs(0, [], 0)
        return res 

    def permute(self, nums: list[int]) -> list[list[int]]:
        if len(nums) == 0:
            return [[]]

        perms = self.permute(nums[1:])
        res = []

        for perm in perms:
            for i in range(len(perm) + 1):
                perm_copy = perm.copy()
                perm_copy.insert(i, nums[0])
                res.append(perm_copy)

        return res 

    def subsetsWithDup(self, nums: list[int]) -> list[list[int]]:
        nums.sort()
        res, subset = [], []

        def dfs(i):
            if i >= len(nums):
                res.append(subset.copy())
                return 

            subset.append(nums[i])
            dfs(i + 1)
            subset.pop()

            while i + 1 < len(nums) and nums[i] == nums[i+1]:
                i += 1

            dfs(i + 1)

        dfs(0)
        return res

    def generateParenthesis(self, n: int) -> list[str]:
        stack, res = [], []
        
        def backtrack(o, c):
            if o == c == n:
                res.append("".join(stack))
                return 

            if o < n:
                stack.append("(")
                backtrack(o+1, c)
                stack.pop()

            if c < o:
                stack.append(")")
                backtrack(o, c+1)
                stack.pop()

        backtrack(0, 0)
        return res 

    def exist(self, board: list[list[str]], word: str) -> bool:
        rows, cols = len(board), len(board[0])
        path = set() #Stores (row, col)

        def dfs(r, c, i):
            if i == len(word):
                return True

            if (r < 0 or c < 0 or 
              r >= rows or c >= cols or 
              word[i] != board[r][c] or 
              (r, c) in path):
                return False

            path.add((r, c))
            res = (dfs(r + 1, c, i + 1) or 
                dfs(r - 1, c, i + 1) or 
                dfs(r, c + 1, i + 1) or 
                dfs(r, c - 1, i + 1))

            path.remove((r, c))
            return res

        for row in range(rows):
            for col in range(cols):
                if dfs(row, col, 0): 
                    return True

        return False

    def partition(self, s: str) -> list[list[str]]:
        res, sub = [], []

        def dfs(i):
            if i >= len(s):
                res.append(sub.copy())
                return

            for j in range(i, len(s)):
                if self.isPali(s, i, j):
                    sub.append(s[i:j+1])
                    dfs(j+1)
                    sub.pop()

        dfs(0)
        return res 

    def isPali(self, string, l, r):
        while l <= r:
            if string[l] != string[r]:
                return False

            l = l + 1
            r = r - 1
            
        return True

    def letterCombinations(self, digits: str) -> list[str]:
        hashmap = {"2": "abc", "3": "def", "4": "ghi", "5": "jkl", "6": "mno", "7": "pqrs", "8": "tuv", "9": "wxyz"}
        res = []

        def backtrack(i, crr):
            if len(crr) == len(digits):
                res.append(crr)
                return 

            for char in hashmap[digits[i]]:
                backtrack(i + 1, crr + char)

        if digits:
            backtrack(0, "")

        return res

    def kClosest(self, points: list[list[int]], k: int) -> list[list[int]]:
        self.heap = []
        i = 0

        for point in points:
            d = self.distance(point)
            
            self.heap.append((d, point))
            self.sift_up(i)
            i += 1

            if i > k:
                self.remove()
                i -= 1

        res = []
        for (d, point) in self.heap:
            res.append(point)

        return res

    def distance(self, point):
        x, y = point
        return (x*x + y*y)

    def sift_up(self, i):
        arr = self.heap
        n = len(arr)
        p = (i - 1) // 2
        
        while i > 0 and arr[i] > arr[p]:
            arr[i], arr[p] = arr[p], arr[i]
            i = p
            p = (i - 1) // 2

    def remove(self):
        self.heap[0] = self.heap[-1]
        self.heap.pop()
        self.sift_down(0)

    def sift_down(self, i):
        arr = self.heap
        n = len(arr)

        while True:
            largest = i
            l = 2 * i + 1
            r = 2 * i + 2

            if l < n and arr[l] > arr[largest]:
                largest = l
            if r < n and arr[r] > arr[largest]:
                largest = r

            if largest == i:
                break

            arr[i], arr[largest] = arr[largest], arr[i]
            i = largest

    def kClosest_heapq(self, points: list[list[int]], k: int) -> list[list[int]]:
        # Use min heap 
        heap = []
        for x, y in points:
            d = x*x + y*y
            heap.append([d, x, y])

        heapq.heapify(heap)

        res = []
        while k > 0:
            point = heapq.heappop(heap)
            res.append(point[1:])
            k -= 1

        return res 

    def findKthLargest(self, nums: list[int], k: int) -> int:
        self.heap = []
        for num in nums:
            self.add(num)
            if len(self.heap) > k:
                self.remove()

        return self.heap[0]

    def remove(self):
        self.heap[0] = self.heap[-1]
        self.heap.pop()
        self.sift_down(0)

    def sift_down(self, i):
        heap = self.heap
        n = len(heap)

        while True:
            largest = i 
            l = 2 * i + 1
            r = 2 * i + 2

            if l < n and heap[l] < heap[largest]:
                largest = l

            if r < n and heap[r] < heap[largest]:
                largest = r

            if largest == i:
                break

            heap[i], heap[largest] = heap[largest], heap[i]
            i = largest

    def add(self, num):
        heap = self.heap
        heap.append(num)
        i = len(heap) - 1

        while i > 0:
            p = (i - 1) // 2
            if heap[i] >= heap[p]:
                break
            
            heap[i], heap[p] = heap[p], heap[i]
            i = p

    def leastInterval(self, tasks: list[str], n: int) -> int:
        count = Counter(tasks)
        heap = [-cnt for cnt in count.values()]
        heapq.heapify(heap)

        time = 0
        queue = deque()

        while heap or queue:
            time += 1

            if heap:
                cnt = heapq.heappop(heap) + 1
                if cnt:
                    queue.append([cnt, time + n])
            
            if queue and queue[0][1] == time:
                heapq.heappush(heap, queue.popleft()[0])

        return time

    def numIslands(self, grid: list[list[str]]) -> int:
        islands = 0
        rows, cols = len(grid), len(grid[0])

        def dfs(r, c):
            if (r < 0 or r > rows - 1 or 
              c < 0 or c > cols - 1 or 
              grid[r][c] == "0"):
                return 

            grid[r][c] = "0"

            dfs(r-1, c)
            dfs(r+1, c)
            dfs(r, c-1)
            dfs(r, c+1)

        for r in range(rows):
            for c in range(cols):
                if grid[r][c] == "1":
                    islands += 1
                    dfs(r, c)

        return islands

    def maxAreaOfIsland(self, grid: list[list[int]]) -> int:
        maxArea = 0
        rows, cols = len(grid), len(grid[0])

        def dfs(r, c):
            if (r < 0 or r > rows-1 or 
              c < 0 or c > cols-1 or 
              grid[r][c] == 0):
                return 0

            grid[r][c] = 0
            return 1 + dfs(r+1, c) + dfs(r-1, c) + dfs(r, c+1) +  dfs(r, c-1)

        for r in range(rows):
            for c in range(cols):
                if grid[r][c] == 1:
                    maxArea = max(maxArea, dfs(r, c))

        return maxArea

    def cloneGraph(self, node: Optional['Node']) -> Optional['Node']:
        graphs = defaultdict(dict)

        def clone(node):
            if node in graphs:
                return graphs[node]

            copy = Node(node.val)
            graphs[node] = copy

            for neighbor in node.neighbors:
                copy.neighbors.append(clone(neighbor))

            return copy

        return clone(node) if node else None

    def islandsAndTreasure(self, grid: list[list[int]]) -> None:
        rows, cols = len(grid), len(grid[0])
        visit = set()
        queue = deque()

        def addRoom(r, c):
            if (r < 0 or r == rows or 
              c < 0 or c == cols or 
              (r, c) in visit or 
              grid[r][c] == -1):
                return 

            visit.add((r, c))
            queue.append([r, c])

        for r in range(rows):
            for c in range(cols):
                if grid[r][c] == 0:
                    visit.add((r, c))
                    queue.append([r, c])

        dist = 0
        while queue:
            for i in range(len(queue)):
                r, c = queue.popleft()
                grid[r][c] = dist

                addRoom(r + 1, c)
                addRoom(r - 1, c)
                addRoom(r, c + 1)
                addRoom(r, c - 1)

            dist += 1

    def orangesRotting(self, grid: list[list[int]]) -> int:
        rows, cols = len(grid), len(grid[0])
        queue = deque()
        time, fresh = 0, 0

        for r in range(rows):
            for c in range(cols):
                if grid[r][c] == 2:
                    queue.append([r, c])

                elif grid[r][c] == 1:
                    fresh += 1

        directions = [[0, 1], [1, 0], [0, -1], [-1, 0]]
        while queue and fresh > 0:
            for i in range(len(queue)):
                r, c = queue.popleft()

                for dr, dc in directions:
                    nr, nc = r + dr, c + dc
                    if nr < 0 or nr >= rows or nc < 0 or nc >= cols or grid[nr][nc] != 1:
                        continue

                    grid[nr][nc] = 2
                    queue.append([nr, nc])
                    fresh -= 1
            
            time += 1

        return time if fresh == 0 else -1

    def pacificAtlantic(self, heights: list[list[int]]) -> list[list[int]]:
        rows, cols = len(heights), len(heights[0])
        pac, atl = set(), set()

        def dfs(r, c, visit, prevHeight):
            if ((r, c) in visit or
              r < 0 or r >= rows or 
              c < 0 or c >= cols or
              heights[r][c] < prevHeight):
                return 

            visit.add((r,c))

            dfs(r+1, c, visit, heights[r][c])
            dfs(r-1, c, visit, heights[r][c])
            dfs(r, c+1, visit, heights[r][c])
            dfs(r, c-1, visit, heights[r][c])

        for r in range(rows):
            dfs(r, 0, pac, heights[r][0])
            dfs(r, cols-1, atl, heights[r][cols-1])

        for c in range(cols):
            dfs(0, c, pac, heights[0][c])
            dfs(rows-1, c, atl, heights[rows-1][c])

        res = []
        for r in range(rows):
            for c in range(cols):
                if (r, c) in pac and (r, c) in atl:
                    res.append([r,c])

        return res 

    def solve(self, board: list[list[str]]) -> None:
        rows, cols = len(board), len(board[0])

        def capture(r, c):
            if (r < 0 or r >= rows or c < 0 or c >= cols or board[r][c] != "O"):
                return 

            board[r][c] = "T"
            
            capture(r+1, c)
            capture(r-1, c)
            capture(r, c+1)
            capture(r, c-1)

        for r in range(rows):
            for c in range(cols):
                if board[r][c] == "O" and (r in [0, rows-1] or c in [0, cols-1]):
                    capture(r, c)

        for r in range(rows):
            for c in range(cols):
                if board[r][c] == "O":
                    board[r][c] = "X"

        for r in range(rows):
            for c in range(cols):
                if board[r][c] == "T":
                    board[r][c] = "O"

    def canFinish(self, numCourses: int, prerequisites: list[list[int]]) -> bool:
        visit = set()
        preReqs = {i:[] for i in range(numCourses)} # Course: Pre Reqs

        for course, preReq in prerequisites:
            preReqs[course].append(preReq)

        def dfs(course):
            if course in visit:
                return False 
            if preReqs[course] == []:
                return True 

            visit.add(course)
            for preReq in preReqs[course]:
                if not dfs(preReq): return False

            visit.remove(course)
            preReqs[course] = []
            
            return True

        for course in range(numCourses):
            if not dfs(course): return False 

        return True

    def findOrder(self, numCourses: int, prerequisites: list[list[int]]) -> list[int]:
        preMap = { i:[] for i in range(numCourses) }
        visit, cycle = set(), set()
        res = []

        for course, preReq in prerequisites:
            preMap[course].append(preReq)

        def dfs(course):
            if course in cycle:
                return False
            if course in visit:
                return True

            cycle.add(course)
            for preReq in preMap[course]:
                if not dfs(preReq): return False

            cycle.remove(course)
            visit.add(course)
            res.append(course)

            return True

        for course in range(numCourses):
            if not dfs(course): return []

        return res

    def validTree(self, n: int, edges: list[list[int]]) -> bool:
        if not n:
            return True
        
        visit = set()
        neighbours = { i:[] for i in range(n) }
        for n1, n2 in edges:
            neighbours[n1].append(n2)
            neighbours[n2].append(n1)

        def dfs(node, prev):
            if node in visit:
                return False

            visit.add(node)
            for neighbour in neighbours[node]:
                if neighbour == prev:
                    continue
                if not dfs(neighbour, node):
                    return False

            return True 

        return dfs(0, -1) and len(visit) == n 

    def countComponents(self, n: int, edges: list[list[int]]) -> int:
        par = [ i for i in range(n) ]
        rank = [1] * n

        def find(n1):
            res = n1 
            while res != par[res]:
                par[res] = par[par[res]] 
                res = par[res]

            return res

        def union(n1, n2):
            p1, p2 = find(n1), find(n2)
            if p1 == p2:
                return 0

            if rank[p2] > rank[p1]:
                par[p1] = p2
                rank[p2] += 1
            else:
                par[p2] = p1
                rank[p1] += 1

            return 1

        res = n
        for n1, n2 in edges:
            res -= union(n1,n2)
            
        return res 

    def findRedundantConnection(self, edges: list[list[int]]) -> list[int]:
        n = len(edges)
        par = [ i for i in range(n + 1) ]
        rank = [1] * (n + 1)

        def find(node):
            res = node
            while res != par[res]:
                res = par[res]

            return res

        def union(n1, n2):
            p1, p2 = find(n1), find(n2)
            if p1 == p2:
                return False

            if rank[p1] > rank[p2]:
                par[p2] = p1
                rank[p1] += 1
            else:
                par[p1] = p2
                rank[p2] += 1

            return True

        for n1, n2 in edges:
            if not union(n1, n2):
                return [n1, n2]

    def maxSubArray(self, nums: list[int]) -> int:
        crr, res = nums[0], nums[0]

        for i in range(1, len(nums)):
            crr = max(nums[i], crr + nums[i])
            res = max(res, crr)

        return res

    def canJump(self, nums: list[int]) -> bool:
        goal = len(nums) - 1
        for i in range(len(nums) - 1, -1, -1):
            if i + nums[i] >= goal:
                goal = i

        return True if goal == 0 else False

    def jump(self, nums: list[int]) -> int:
        l, r, res = 0, 0, 0

        while r < len(nums) - 1:
            farthest = 0
            for i in range(l, r + 1):
                farthest = max(farthest, i + nums[i])
            l = r + 1
            r = farthest
            res += 1

        return res

    def canCompleteCircuit(self, gas: list[int], cost: list[int]) -> int:
        if sum(gas) < sum(cost):
            return -1

        total, res = 0, 0
        diff = [0] * len(gas)

        for i in range(len(gas)):
            total += (gas[i] - cost[i])
            
            if total < 0:
                total = 0
                res = i + 1

        return res 

    def isNStraightHand(self, hand: list[int], groupSize: int) -> bool:
        if len(hand) % groupSize:
            return False 

        count = {}
        for c in hand:
            count[c] = 1 + count.get(c, 0)
        
        heap = list(count.keys())
        heapq.heapify(heap)
        while heap:
            first = heap[0]

            for i in range(first, first + groupSize):
                if i not in count:
                    return False

                count[i] -= 1
                if count[i] == 0:
                    if i != heap[0]:
                        return False

                    heapq.heappop(heap)

        return True

    def mergeTriplets(self, triplets: list[list[int]], target: list[int]) -> bool:
        valid = set()
        for t in triplets:
            if t[0] > target[0] or t[1] > target[1] or t[2] > target[2]:
                continue
            
            for i, v in enumerate(t):
                if v == target[i]:
                    valid.add(i)

        return len(valid) == 3

ans = Solution()
print(ans.removeNthFromEnd([1,2,3,4], 2))