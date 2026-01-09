
//! # Rust基础语法教程 - 为Java程序员准备
//! 
//! 本模块系统地介绍Rust的基础语法，并与Java进行对比
//! 适合有Java背景的开发者快速上手Rust

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::thread;

/// # 1. 变量与可变性
/// 
/// Rust默认变量是不可变的，需要显式声明mut才能修改
/// Java中所有变量默认都是可变的（除非用final修饰）
pub fn variables_and_mutability() {
    println!("\n=== 1. 变量与可变性 ===");
    
    // Rust: 不可变变量（默认）
    let x = 5;
    println!("不可变变量 x = {}", x);
    // x = 6; // 编译错误！不能修改不可变变量
    
    // Java等价代码:
    // final int x = 5;
    // x = 6; // 编译错误
    
    // Rust: 可变变量（需要mut关键字）
    let mut y = 10;
    println!("可变变量 y = {}", y);
    y = 20;
    println!("修改后 y = {}", y);
    
    // Java等价代码:
    // int y = 10;
    // y = 20;
    
    // Rust: 常量（编译时确定，必须标注类型）
    const MAX_POINTS: u32 = 100_000;
    println!("常量 MAX_POINTS = {}", MAX_POINTS);
    
    // Java等价代码:
    // public static final int MAX_POINTS = 100_000;
    
    // Rust: 变量遮蔽（shadowing）- 可以重新声明同名变量
    let z = 5;
    let z = z + 1; // 创建新变量，遮蔽旧变量
    let z = z * 2;
    println!("遮蔽后的 z = {}", z);
    
    // Java中没有直接等价的概念，需要使用不同的变量名
}

/// # 2. 数据类型
/// 
/// Rust是静态类型语言，编译时必须知道所有变量的类型
/// 与Java类似，但Rust有更丰富的基础类型
pub fn data_types() {
    println!("\n=== 2. 数据类型 ===");
    
    // 整数类型
    let a: i8 = -128;      // 8位有符号整数 (-128 to 127)
    let b: u8 = 255;       // 8位无符号整数 (0 to 255)
    let c: i32 = -100;     // 32位有符号整数（默认整数类型）
    let d: u64 = 1000;     // 64位无符号整数
    println!("整数: i8={}, u8={}, i32={}, u64={}", a, b, c, d);
    
    // Java等价:
    // byte a = -128;
    // short b = 255; // Java没有无符号类型
    // int c = -100;
    // long d = 1000L;
    
    // 浮点类型
    let e: f32 = 3.14;     // 32位浮点数
    let f: f64 = 2.718;    // 64位浮点数（默认浮点类型）
    println!("浮点: f32={}, f64={}", e, f);
    
    // Java等价:
    // float e = 3.14f;
    // double f = 2.718;
    
    // 布尔类型
    let g: bool = true;
    println!("布尔: {}", g);
    
    // Java等价:
    // boolean g = true;
    
    // 字符类型（Unicode标量值，4字节）
    let h: char = '中';
    let i: char = '😊';
    println!("字符: {}, {}", h, i);
    
    // Java等价:
    // char h = '中'; // Java的char是2字节，可能无法表示所有Unicode字符
    
    // 元组类型（固定长度，可包含不同类型）
    let tuple: (i32, f64, char) = (500, 6.4, 'A');
    let (x, y, z) = tuple; // 解构
    println!("元组: ({}, {}, {})", x, y, z);
    println!("元组访问: tuple.0={}, tuple.1={}", tuple.0, tuple.1);
    
    // Java没有直接等价的元组，需要创建类或使用Pair等工具类
    
    // 数组类型（固定长度，相同类型）
    let array: [i32; 5] = [1, 2, 3, 4, 5];
    println!("数组: {:?}", array);
    println!("数组长度: {}", array.len());
    
    // Java等价:
    // int[] array = {1, 2, 3, 4, 5};
    // System.out.println(array.length);
}

/// # 3. 所有权系统（Rust最核心的概念）
/// 
/// Rust通过所有权系统在编译时管理内存，无需垃圾回收器
/// Java使用垃圾回收器在运行时管理内存
pub fn ownership_system() {
    println!("\n=== 3. 所有权系统 ===");
    
    // 规则1: 每个值都有一个所有者
    let s1 = String::from("hello");
    println!("s1 = {}", s1);
    
    // Java等价:
    // String s1 = "hello";
    
    // 规则2: 值在任意时刻只能有一个所有者
    let s2 = s1; // s1的所有权移动到s2，s1不再有效
    // println!("{}", s1); // 编译错误！s1已失效
    println!("s2 = {}", s2);
    
    // Java中的等价操作不会使s1失效:
    // String s2 = s1; // 只是复制引用，s1仍然有效
    
    // 规则3: 当所有者离开作用域，值将被丢弃
    {
        let s3 = String::from("scope");
        println!("s3 = {}", s3);
    } // s3在这里被自动释放
    // println!("{}", s3); // 编译错误！s3已超出作用域
    
    // Java等价:
    // {
    //     String s3 = "scope";
    // } // s3超出作用域，但内存由GC稍后回收
    
    // 克隆（深拷贝）
    let s4 = String::from("clone");
    let s5 = s4.clone(); // 显式克隆，s4仍然有效
    println!("s4 = {}, s5 = {}", s4, s5);
    
    // Java等价:
    // String s4 = "clone";
    // String s5 = new String(s4); // 或 s4.clone()
    
    // 基本类型的复制（实现了Copy trait）
    let x = 5;
    let y = x; // 复制而非移动，x仍然有效
    println!("x = {}, y = {}", x, y);
    
    // Java中基本类型也是复制:
    // int x = 5;
    // int y = x;
}

/// # 4. 引用与借用
/// 
/// 引用允许使用值但不获取所有权
/// 类似Java的引用，但有严格的借用规则
pub fn references_and_borrowing() {
    println!("\n=== 4. 引用与借用 ===");
    
    // 不可变引用（可以有多个）
    let s1 = String::from("hello");
    let len = calculate_length(&s1); // 借用s1
    println!("'{}' 的长度是 {}", s1, len); // s1仍然有效
    
    // Java等价:
    // String s1 = "hello";
    // int len = calculateLength(s1); // 传递引用
    
    // 可变引用（同一时间只能有一个）
    let mut s2 = String::from("hello");
    change(&mut s2);
    println!("修改后: {}", s2);
    
    // Java等价:
    // StringBuilder s2 = new StringBuilder("hello");
    // change(s2);
    
    // 借用规则演示
    let mut s3 = String::from("test");
    
    // 规则1: 可以有多个不可变引用
    let r1 = &s3;
    let r2 = &s3;
    println!("r1 = {}, r2 = {}", r1, r2);
    
    // 规则2: 不可变引用和可变引用不能同时存在
    let r3 = &mut s3;
    // println!("{}", r1); // 编译错误！r1是不可变引用，与r3冲突
    r3.push_str(" modified");
    println!("r3 = {}", r3);
    
    // Java没有这样的编译时检查，需要程序员自己保证线程安全
}

fn calculate_length(s: &String) -> usize {
    s.len()
}

fn change(s: &mut String) {
    s.push_str(", world");
}

/// # 5. 结构体
/// 
/// Rust的结构体类似Java的类，但没有继承
pub fn structs() {
    println!("\n=== 5. 结构体 ===");
    
    // 定义和实例化结构体
    #[derive(Debug, Clone)]
    struct User {
        username: String,
        email: String,
        sign_in_count: u64,
        active: bool,
    }
    
    // Java等价:
    // public class User {
    //     private String username;
    //     private String email;
    //     private long signInCount;
    //     private boolean active;
    // }
    
    let user1 = User {
        email: String::from("user@example.com"),
        username: String::from("user123"),
        active: true,
        sign_in_count: 1,
    };
    
    println!("用户: {:?}", user1);
    
    // 结构体更新语法
    let user2 = User {
        email: String::from("another@example.com"),
        ..user1.clone() // 其他字段从user1复制
    };
    
    println!("用户2: {:?}", user2);
    
    // 元组结构体
    struct Color(i32, i32, i32);
    let black = Color(0, 0, 0);
    println!("颜色: ({}, {}, {})", black.0, black.1, black.2);
    
    // Java需要创建完整的类
}

/// # 6. 枚举与模式匹配
/// 
/// Rust的枚举比Java强大得多，可以携带数据
pub fn enums_and_pattern_matching() {
    println!("\n=== 6. 枚举与模式匹配 ===");
    
    // 简单枚举
    #[derive(Debug)]
    enum IpAddrKind {
        V4,
        V6,
    }
    
    let four = IpAddrKind::V4;
    println!("IP类型: {:?}", four);
    
    // Java等价:
    // public enum IpAddrKind {
    //     V4, V6
    // }
    
    // 携带数据的枚举（Java枚举无法直接实现）
    #[derive(Debug)]
    enum IpAddr {
        V4(u8, u8, u8, u8),
        V6(String),
    }
    
    let home = IpAddr::V4(127, 0, 0, 1);
    let loopback = IpAddr::V6(String::from("::1"));
    println!("IP地址: {:?}, {:?}", home, loopback);
    
    // Java需要使用继承或组合来实现类似功能
    
    // match表达式（类似Java的switch，但更强大）
    match home {
        IpAddr::V4(a, b, c, d) => {
            println!("IPv4地址: {}.{}.{}.{}", a, b, c, d);
        }
        IpAddr::V6(addr) => {
            println!("IPv6地址: {}", addr);
        }
    }
    
    // Java 14+的switch表达式:
    // String result = switch (ipAddr) {
    //     case V4 -> "IPv4";
    //     case V6 -> "IPv6";
    // };
    
    // Option枚举（Rust没有null）
    let some_number = Some(5);
    let no_number: Option<i32> = None;
    
    match some_number {
        Some(n) => println!("数字是: {}", n),
        None => println!("没有数字"),
    }
    
    // Java等价:
    // Optional<Integer> someNumber = Optional.of(5);
    // Optional<Integer> noNumber = Optional.empty();
    // someNumber.ifPresent(n -> System.out.println("数字是: " + n));
    
    // if let简化语法
    if let Some(n) = some_number {
        println!("if let: 数字是 {}", n);
    }
}

/// # 7. 错误处理
/// 
/// Rust使用Result<T, E>类型处理可恢复错误
/// 不使用异常机制（与Java不同）
pub fn error_handling() {
    println!("\n=== 7. 错误处理 ===");
    
    // Result枚举
    fn divide(a: f64, b: f64) -> Result<f64, String> {
        if b == 0.0 {
            Err(String::from("除数不能为零"))
        } else {
            Ok(a / b)
        }
    }
    
    // Java等价:
    // public double divide(double a, double b) throws ArithmeticException {
    //     if (b == 0.0) {
    //         throw new ArithmeticException("除数不能为零");
    //     }
    //     return a / b;
    // }
    
    // match处理Result
    match divide(10.0, 2.0) {
        Ok(result) => println!("10 / 2 = {}", result),
        Err(e) => println!("错误: {}", e),
    }
    
    match divide(10.0, 0.0) {
        Ok(result) => println!("10 / 0 = {}", result),
        Err(e) => println!("错误: {}", e),
    }
    
    // Java等价:
    // try {
    //     double result = divide(10.0, 0.0);
    // } catch (ArithmeticException e) {
    //     System.out.println("错误: " + e.getMessage());
    // }
    
    // unwrap和expect（不推荐在生产代码中使用）
    let result = divide(10.0, 2.0).unwrap(); // 如果是Err会panic
    println!("unwrap结果: {}", result);
    
    let result = divide(10.0, 2.0).expect("除法失败"); // 自定义panic消息
    println!("expect结果: {}", result);
    
    // ?操作符（错误传播）
    fn calculate() -> Result<f64, String> {
        let a = divide(10.0, 2.0)?; // 如果是Err，直接返回
        let b = divide(a, 2.0)?;
        Ok(b)
    }
    
    match calculate() {
        Ok(result) => println!("计算结果: {}", result),
        Err(e) => println!("计算错误: {}", e),
    }
    
    // Java等价（需要在方法签名中声明throws）:
    // public double calculate() throws ArithmeticException {
    //     double a = divide(10.0, 2.0);
    //     double b = divide(a, 2.0);
    //     return b;
    // }
}

/// # 8. 泛型
/// 
/// Rust的泛型与Java类似，但有trait约束
pub fn generics() {
    println!("\n=== 8. 泛型 ===");
    
    // 泛型函数
    fn largest<T: PartialOrd>(list: &[T]) -> &T {
        let mut largest = &list[0];
        for item in list {
            if item > largest {
                largest = item;
            }
        }
        largest
    }
    
    // Java等价:
    // public static <T extends Comparable<T>> T largest(T[] list) {
    //     T largest = list[0];
    //     for (T item : list) {
    //         if (item.compareTo(largest) > 0) {
    //             largest = item;
    //         }
    //     }
    //     return largest;
    // }
    
    let numbers = vec![34, 50, 25, 100, 65];
    let result = largest(&numbers);
    println!("最大数字: {}", result);
    
    let chars = vec!['y', 'm', 'a', 'q'];
    let result = largest(&chars);
    println!("最大字符: {}", result);
    
    // 泛型结构体
    #[derive(Debug)]
    struct Point<T> {
        x: T,
        y: T,
    }
    
    let integer_point = Point { x: 5, y: 10 };
    let float_point = Point { x: 1.0, y: 4.0 };
    println!("整数点: {:?}", integer_point);
    println!("浮点点: {:?}", float_point);
    
    // Java等价:
    // public class Point<T> {
    //     private T x;
    //     private T y;
    // }
}

/// # 9. Trait（类似Java的接口）
/// 
/// Trait定义共享行为，类似Java的interface
pub fn traits() {
    println!("\n=== 9. Trait ===");
    
    // 定义trait
    trait Summary {
        fn summarize(&self) -> String;
        
        // 默认实现
        fn default_summary(&self) -> String {
            String::from("(阅读更多...)")
        }
    }
    
    // Java等价:
    // public interface Summary {
    //     String summarize();
    //     
    //     default String defaultSummary() {
    //         return "(阅读更多...)";
    //     }
    // }
    
    struct Article {
        title: String,
        content: String,
    }
    
    // 为结构体实现trait
    impl Summary for Article {
        fn summarize(&self) -> String {
            format!("{}: {}", self.title, self.content)
        }
    }
    
    // Java等价:
    // public class Article implements Summary {
    //     @Override
    //     public String summarize() {
    //         return title + ": " + content;
    //     }
    // }
    
    let article = Article {
        title: String::from("Rust教程"),
        content: String::from("学习Rust基础语法"),
    };
    
    println!("文章摘要: {}", article.summarize());
    println!("默认摘要: {}", article.default_summary());
    
    // trait作为参数
    fn notify(item: &impl Summary) {
        println!("通知: {}", item.summarize());
    }
    
    notify(&article);
    
    // Java等价:
    // public void notify(Summary item) {
    //     System.out.println("通知: " + item.summarize());
    // }
}

/// # 10. 生命周期
/// 
/// Rust的生命周期确保引用始终有效
/// Java没有这个概念（由GC管理）
pub fn lifetimes() {
    println!("\n=== 10. 生命周期 ===");
    
    // 生命周期注解
    fn longest<'a>(x: &'a str, y: &'a str) -> &'a str {
        if x.len() > y.len() {
            x
        } else {
            y
        }
    }
    
    // 'a表示返回的引用的生命周期与参数中较短的那个相同
    
    let string1 = String::from("long string");
    let string2 = String::from("short");
    
    let result = longest(string1.as_str(), string2.as_str());
    println!("最长的字符串: {}", result);
    
    // Java不需要生命周期注解，因为有GC:
    // public String longest(String x, String y) {
    //     return x.length() > y.length() ? x : y;
    // }
    
    // 结构体中的生命周期
    #[derive(Debug)]
    struct ImportantExcerpt<'a> {
        part: &'a str,
    }
    
    let novel = String::from("Call me Ishmael. Some years ago...");
    let first_sentence = novel.split('.').next().expect("找不到'.'");
    let excerpt = ImportantExcerpt {
        part: first_sentence,
    };
    
    println!("摘录: {:?}", excerpt);
}

/// # 11. 闭包
/// 
/// Rust的闭包类似Java的Lambda表达式
pub fn closures() {
    println!("\n=== 11. 闭包 ===");
    
    // 简单闭包
    let add_one = |x: i32| -> i32 { x + 1 };
    println!("5 + 1 = {}", add_one(5));
    
    // Java等价:
    // Function<Integer, Integer> addOne = x -> x + 1;
    // System.out.println(addOne.apply(5));
    
    // 类型推断的闭包
    let add_two = |x| x + 2;
    println!("5 + 2 = {}", add_two(5));
    
    // 捕获环境变量
    let multiplier = 3;
    let multiply = |x| x * multiplier;
    println!("5 * 3 = {}", multiply(5));
    
    // Java等价:
    // int multiplier = 3;
    // Function<Integer, Integer> multiply = x -> x * multiplier;
    
    // 使用闭包的迭代器
    let numbers = vec![1, 2, 3, 4, 5];
    let doubled: Vec<i32> = numbers.iter().map(|x| x * 2).collect();
    println!("翻倍: {:?}", doubled);
    
    // Java等价:
    // List<Integer> numbers = Arrays.asList(1, 2, 3, 4, 5);
    // List<Integer> doubled = numbers.stream()
    //     .map(x -> x * 2)
    //     .collect(Collectors.toList());
    
    // 过滤
    let evens: Vec<i32> = numbers.iter().filter(|x| *x % 2 == 0).copied().collect();
    println!("偶数: {:?}", evens);
    
    // Java等价:
    // List<Integer> evens = numbers.stream()
    //     .filter(x -> x % 2 == 0)
    //     .collect(Collectors.toList());
}

/// # 12. 集合类型
/// 
/// Rust的标准集合类型
pub fn collections() {
    println!("\n=== 12. 集合类型 ===");
    
    // Vector（动态数组）
    let mut vec = Vec::new();
    vec.push(1);
    vec.push(2);
    vec.push(3);
    println!("Vector: {:?}", vec);
    
    // Java等价:
    // ArrayList<Integer> vec = new ArrayList<>();
    // vec.add(1);
    // vec.add(2);
    
    // 使用宏创建
    let vec2 = vec![1, 2, 3, 4, 5];
    println!("Vector2: {:?}", vec2);
    
    // 访问元素
    let third = &vec2[2];
    println!("第三个元素: {}", third);
    
    match vec2.get(2) {
        Some(third) => println!("安全访问第三个元素: {}", third),
        None => println!("没有第三个元素"),
    }
    
    // HashMap
    let mut scores = HashMap::new();
    scores.insert(String::from("Blue"), 10);
    scores.insert(String::from("Red"), 50);
    println!("HashMap: {:?}", scores);
    
    // Java等价:
    // HashMap<String, Integer> scores = new HashMap<>();
    // scores.put("Blue", 10);
    // scores.put("Red", 50);
    
    // 访问HashMap
    let team_name = String::from("Blue");
    let score = scores.get(&team_name);
    match score {
        Some(s) => println!("{} 队得分: {}", team_name, s),
        None => println!("队伍不存在"),
    }
    
    // 遍历HashMap
    for (key, value) in &scores {
        println!("{}: {}", key, value);
    }
    
    // Java等价:
    // for (Map.Entry<String, Integer> entry : scores.entrySet()) {
    //     System.out.println(entry.getKey() + ": " + entry.getValue());
    // }
}

/// # 13. 并发编程
/// 
/// Rust的并发安全由编译器保证
/// Java依赖运行时检查和程序员的正确使用
pub fn concurrency() {
    println!("\n=== 13. 并发编程 ===");
    
    // 创建线程
    let handle = thread::spawn(|| {
        for i in 1..5 {
            println!("子线程: {}", i);
            thread::sleep(std::time::Duration::from_millis(1));
        }
    });
    
    // Java等价:
    // Thread thread = new Thread(() -> {
    //     for (int i = 1; i < 5; i++) {
    //         System.out.println("子线程: " + i);
    //         Thread.sleep(1);
    //     }
    // });
    // thread.start();
    
    for i in 1..3 {
        println!("主线程: {}", i);
        thread::sleep(std::time::Duration::from_millis(1));
    }
    
    handle.join().unwrap(); // 等待线程完成
    
    // 使用Arc和Mutex共享数据
    let counter = Arc::new(Mutex::new(0));
    let mut handles = vec![];
    
    for _ in 0..10 {
        let counter = Arc::clone(&counter);
        let handle = thread::spawn(move || {
            let mut num = counter.lock().unwrap();
            *num += 1;
        });
        handles.push(handle);
    }
    
    for handle in handles {
        handle.join().unwrap();
    }
    
    println!("计数器结果: {}", *counter.lock().unwrap());
    
    // Java等价:
    // AtomicInteger counter = new AtomicInteger(0);
    // List<Thread> threads = new ArrayList<>();
    // 
    // for (int i = 0; i < 10; i++) {
    //     Thread thread = new Thread(() -> counter.incrementAndGet());
    //     thread.start();
    //     threads.add(thread);
    // }
    // 
    // for (Thread thread : threads) {
    //     thread.join();
    // }
}

/// # 14. 智能指针
/// 
/// Rust的智能指针提供额外的功能和保证
pub fn smart_pointers() {
    println!("\n=== 14. 智能指针 ===");
    
    // Box<T> - 堆分配
    let b = Box::new(5);
    println!("Box: {}", b);
    
    // Java中所有对象都在堆上:
    // Integer b = new Integer(5);
    
    // Rc<T> - 引用计数（单线程）
    use std::rc::Rc;
    let a = Rc::new(5);
    let b = Rc::clone(&a);
    let c = Rc::clone(&a);
    println!("Rc引用计数: {}", Rc::strong_count(&a));
    
    // Java没有直接等价物，但可以手动实现引用计数
    
    // Arc<T> - 原子引用计数（多线程安全）
    let shared = Arc::new(vec![1, 2, 3]);
    let shared_clone = Arc::clone(&shared);
    
    thread::spawn(move || {
        println!("线程中的Arc: {:?}", shared_clone);
    }).join().unwrap();
    
    println!("主线程中的Arc: {:?}", shared);
    
    // Java等价（使用并发集合）:
    // List<Integer> shared = Collections.synchronizedList(new ArrayList<>());
}

/// # 15. 模块系统
///
/// Rust的模块系统用于组织代码
pub fn module_system() {
    println!("\n=== 15. 模块系统 ===");
    
    // Rust使用mod关键字定义模块
    // 模块可以嵌套
    // 默认情况下，模块内容是私有的
    
    println!("模块系统示例:");
    println!("- 使用 mod 关键字定义模块");
    println!("- 使用 pub 关键字公开项");
    println!("- 使用 use 关键字引入路径");
    
    // Java等价:
    // package com.example.myapp;
    // import java.util.*;
    
    // Rust的模块结构:
    // mod front_of_house {
    //     pub mod hosting {
    //         pub fn add_to_waitlist() {}
    //     }
    // }
    //
    // use front_of_house::hosting;
    // hosting::add_to_waitlist();
}

/// 运行所有基础教程示例
pub fn run_all_tutorials() {
    println!("\n╔════════════════════════════════════════════════════════════╗");
    println!("║        Rust基础语法教程 - 为Java程序员准备                ║");
    println!("╚════════════════════════════════════════════════════════════╝");
    
    variables_and_mutability();
    data_types();
    ownership_system();
    references_and_borrowing();
    structs();
    enums_and_pattern_matching();
    error_handling();
    generics();
    traits();
    lifetimes();
    closures();
    collections();
    concurrency();
    smart_pointers();
    module_system();
    
    println!("\n╔════════════════════════════════════════════════════════════╗");
    println!("║                    教程完成！                              ║");
    println!("╚════════════════════════════════════════════════════════════╝");
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_tutorials() {
        // 测试所有教程函数都能正常运行
        variables_and_mutability();
        data_types();
        ownership_system();
        references_and_borrowing();
        structs();
        enums_and_pattern_matching();
        error_handling();
        generics();
        traits();
        lifetimes();
        closures();
        collections();
        concurrency();
        smart_pointers();
        module_system();
    }
}